# FRIS — Football Recruitment Intelligence System

**M.Tech Data Science · Semester III · 2025/26 European football**

[Live Streamlit dashboard](https://footballintelligencesystem.streamlit.app/)

## Problem statement

Football recruitment teams must compare many candidates with different positions, playing time, performance profiles and budgets. FRIS provides a data-driven shortlist of comparable players, explores performance profiles and estimates historical listed market values. It supports scouting decisions; it does not replace a scout or predict guaranteed transfer fees.

## Data

| Source | Purpose |
|---|---|
| [European Top Leagues Player Stats 2025/26 — Kaggle](https://www.kaggle.com/datasets/kaanyorgun/european-top-leagues-player-stats-25-26/data) | FBref-derived season-level player and goalkeeper statistics |
| Transfermarkt-derived player and valuation exports supplied for this project | Identity matching and historical listed market-value labels |
| Supplied separate player profiles and advanced-statistics CSVs | Expected goals (xG), expected assists (xA), and other advanced outfield statistics; exact snapshot date unverified |

The master dataset contains 2,839 player-club records. The scouting pool contains 1,569 unique players across five leagues, including 114 goalkeepers, after a minimum 900-minute and identity-quality filter. There are 1,467 recent valuation labels. The valuation window used for matching is 1 July 2025–12 June 2026, with values dated from 1 May 2026 qualifying for regression. Source extracts and their cross-source identity matches are not independently verified against every official record. The advanced snapshot is separate from the full-season records.

## Methodology

1. **EDA and preprocessing:** inspect duplicates and missing values, filter eligible players, match identities, and normalize counting statistics per 90 minutes for comparisons.
2. **Scouting:** standardize position-specific performance metrics; rank by Euclidean distance or cosine similarity. Filter by league, age, budget and current club.
3. **Exploratory profiling:** PCA retains at least 90% of standardized variance for K-means; choose a cluster count using silhouette score with a minimum cluster-size constraint. The first two PCA dimensions are for visualization. Profile labels describe cluster-average standardized features, not certified tactical roles.
4. **Original regression:** compare median baseline, Linear Regression, Random Forest and Gradient Boosting. Choose the model using five-fold training CV MAE; report a separate 20% test split. The original dashboard estimates avoid in-sample fitted predictions by using out-of-fold values for training players.
5. **Interactive predictor:** match unique normalized name, league and broad position in the advanced snapshot to the main valuation and age records. Use only that snapshot's outfield performance totals; use the original goalkeeper records for keeper statistics. Exclude missing required metrics. For each role, compare a training-median baseline, raw-target Gradient Boosting and Random Forest, and log1p-target Gradient Boosting, Random Forest and Ridge. Select by mean five-fold training CV MAE and evaluate on held-out players. The calculator sends slider inputs to the saved pipeline's `predict()` method and can export the entered statistics and predictions.

## Results

### Original regression (EUR millions)

| Model | CV MAE | Test MAE | Test RMSE | Test R² |
|---|---:|---:|---:|---:|
| Median baseline | 13.83 | 12.12 | 21.32 | -0.096 |
| Linear Regression | 8.99 | 8.06 | 13.75 | 0.545 |
| Random Forest | 7.92 | 6.77 | 12.03 | 0.651 |
| **Gradient Boosting (selected)** | **7.44** | **6.63** | 12.68 | 0.613 |

### Position-specific predictor (EUR millions)

| Position | Selected by CV | Train / test | CV MAE | Test MAE | Median baseline test MAE | Test R² |
|---|---|---:|---:|---:|---:|---:|
| FW | Log Gradient Boosting | 136 / 35 | 10.34 | 15.61 | 23.04 | 0.363 |
| MF | Log Gradient Boosting | 388 / 98 | 10.32 | 11.88 | 18.19 | 0.399 |
| DF | Log Random Forest | 334 / 84 | 7.62 | 10.51 | 13.93 | 0.244 |
| GK | Log Ridge Regression | 88 / 23 | 4.64 | 3.63 | 6.88 | 0.629 |

![Role-model held-out MAE versus the median baseline](docs/role_model_evaluation.png)

All selected role models beat their respective median baseline on the held-out split. Compared with the earlier raw-target Gradient Boosting role models, held-out MAE improved for midfielders and keepers, but worsened slightly for forwards and defenders. The role-model test sets have been examined during prior development and are not a fresh external validation. Role scores and original regression scores are not directly comparable because their populations and feature definitions differ.

### Scouting consistency

For every player, compare the unfiltered Euclidean and cosine top-10 neighbor sets after removing the reference player. Independent uniform lists provide a simple chance-overlap reference.

| Position | Players | Mean common out of 10 | Chance expected common out of 10 |
|---|---:|---:|---:|
| DF | 526 | 6.96 | 0.19 |
| FW | 229 | 6.81 | 0.44 |
| GK | 114 | 5.66 | 0.88 |
| MF | 700 | 6.53 | 0.14 |

![Top-10 neighbor overlap by position](docs/scouting_consistency.png)

This measures internal metric agreement, not recommendation accuracy or successful recruitment.

### Clustering

| Position | Clusters | Silhouette | Example observed profiles |
|---|---:|---:|---|
| DF | 2 | 0.267 | Higher crosses and assists; lower crossing and assist rates |
| MF | 2 | 0.247 | Higher shooting and scoring; higher tackles and interceptions |
| FW | 3 | 0.172 | Higher scoring and shooting; higher crossing and assisting; more fouls drawn with lower shot/goal rates |
| GK | 2 | 0.400 | Higher shot load and goals conceded; higher save and clean-sheet rates |

The weak to modest silhouette scores suggest substantial overlap. The labels summarize the fitted cluster averages, not every player. Retaining 90% variance is a heuristic rather than a validated optimal PCA threshold.

## Limitations

- The label is a listed historical market value, not the actual transfer fee or intrinsic player ability. Team points per match is the original model's most influential permutation feature; the model also uses league context.
- Market-value distributions are skewed. Log targeting can reduce skew but does not remove model error. Role test samples are small, especially forwards and goalkeepers; defender test R² is low.
- Correlated features and permutation importance do not establish causality. Important context such as contract length, injuries and tactical system is missing.
- Advanced-statistics snapshot timing and cross-source matching are not fully verifiable; the models are not live or future-season forecasts.
- No labeled scout judgments or match-level time splits are available to externally validate similarity recommendations.
- Session history is downloadable as CSV; server-side files may be lost after a Streamlit Cloud restart.

## Run locally

Use Python 3.12.

```bash
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

`FRIS_Analysis.ipynb` contains preprocessing, EDA, model training, evaluation and exports. `app.py` contains the dashboard and inference code. The fitted models and generated CSV files are included in `models/` and `results/` respectively; running the notebook reproduces the exports.
