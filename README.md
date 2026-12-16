# Letterboxd Film Rating Prediction & Cross-Platform Reception Analysis

An end-to-end machine learning and data engineering pipeline that predicts Letterboxd community ratings (`average_rating`, `0.5–5.0` scale), segments films into behavioral archetypes, and compares cinephile ratings against Metacritic critic scores (`Metascore`) and audience scores (`User Score`).

## Project Overview

Film reception data is fragmented across platforms with different audience compositions and web architectures:
* **Domain Problem:** Estimate how Letterboxd's cinephile community rates a film from objective metadata, engagement metrics, and cross-platform reception signals, while analyzing polarization between critics, mainstream audiences, and Letterboxd users.
* **Engineering Problem:** Combine a **Wikidata SPARQL** film-ID query, static **JSON-LD + BeautifulSoup** scraping on Letterboxd (`requests`), and headless browser automation (**Playwright** Chromium) on Metacritic into a reproducible dataset without losing rows when external coverage is partial.

## Pipeline Architecture

1. **Data Collection (`PART I — DATA`):**
   * Queries Wikidata SPARQL (`P31 = wd:Q11424`, `P6127` Letterboxd ID, publication year $\ge 1970$) and scrapes Letterboxd JSON-LD metadata + HTML fallback fields (`slug`, `title`, `year`, `runtime_mins`, `directors`, `genres`, `countries`, `rating_count`, `review_count`, `average_rating`) with periodic CSV checkpoints (`data/letterboxd_raw.csv`).
2. **Data Understanding, Cleaning & Feature Engineering:**
   * Audits `1,200` raw records, drops unrated/incomplete rows to yield **`712` clean films**, imputes minor missing metadata using medians/defaults, and engineers features including `film_age`, `log_rating_count`, `log_review_count`, `review_to_rating_ratio`, `country_count`, `is_english_country`, `genre_count`, and binary indicators for the top 10 genres (`data/letterboxd_clean.csv`).
3. **Exploratory Data Analysis (EDA) & Unsupervised Learning:**
   * Visualizes rating distributions (`Mean = 3.17`), genre boxplots, film age vs. rating/popularity (`Survivorship Bias`), and numerical correlation heatmaps.
   * Applies `StandardScaler`, **K-Means (`k=3`)**, and **2D PCA** (`PC1 = 31.0%`, `PC2 = 24.9%`) to profile three distinct film clusters across `712` films.
4. **Baseline Supervised Modeling (`5` Models):**
   * Splits data (`random_state=42`: `498` train, `107` validation, `107` test), scales features strictly on the training set (`StandardScaler`) for scale-sensitive models to prevent data leakage, and tunes/evaluates **Linear Regression**, **Ridge Regression**, **KNN Regressor**, **SVR (RBF Kernel)**, and **Random Forest** alongside directional impact, Gini feature importance, and residual error inspection.
5. **Interactive "What If..." Simulator:**
   * Provides an `ipywidgets` interface (`predict_hypothetical_movie`) to test hypothetical film attributes (runtime, release year, expected ratings/reviews, co-production count, English-speaking origin, and genres) against the trained Random Forest model.
6. **Metacritic Enrichment via Playwright & Before/After Benchmark:**
   * Scrapes Metacritic search and movie pages asynchronously with **Playwright** (`data/metacritic_raw.csv`), validates title/year and slug matches (`is_valid_slug_match`) to filter out substring mismatches (such as short numeric titles), left-joins onto all `712` Letterboxd films, adds `has_metacritic`, imputes missing scores with medians, normalizes to a `0–5` scale (`metascore_5`, `user_score_5`), and computes `critic_user_gap` (`data/letterboxd_enriched.csv`).
7. **Neural Network (`MLPRegressor`) & 6-Model Comparison:**
   * Benchmarks an `MLPRegressor` (`hidden_layer_sizes=(32, 16)`, `activation="relu"`, `alpha=1.0`, `max_iter=1000`, `random_state=42`) on the scaled enriched features with training loss curve and actual-vs.-predicted diagnostics, contrasting neural network behavior on small tabular datasets against tree ensembles.

## Key Results

### Enriched Dataset Benchmark (Test Set, `n = 107`)

After enriching `712` Letterboxd films with **`234` verified Metacritic matches**, **Random Forest (Tuned)** improved from `Test R² = 0.4318` (`Test RMSE = 0.3992`) on the 17-feature baseline to **`Test R² = 0.4471`** (`Test RMSE = 0.3938`, `Test MAE = 0.2816`) overall, and reached **`Test R² = 0.5563`** on the Metacritic-matched test subset (`n = 32`).

| Rank | Model | Test MAE | Test RMSE | Test R² |
| :--- | :--- | :---: | :---: | :---: |
| 1 | **Random Forest (Tuned)** | `0.2816` | `0.3938` | `0.4471` |
| 2 | **Ridge Regression** | `0.2971` | `0.4222` | `0.3644` |
| 3 | **Linear Regression** | `0.2977` | `0.4231` | `0.3617` |
| 4 | **KNN Regressor** | `0.3103` | `0.4299` | `0.3412` |
| 5 | **SVR (RBF)** | `0.3005` | `0.4329` | `0.3319` |
| 6 | **Neural Network (MLP)** | `0.3328` | `0.4571` | `0.2551` |

## Repository Structure

```text
├── data/
│   ├── letterboxd_raw.csv         # Raw scraped Letterboxd records (1,200 rows)
│   ├── letterboxd_clean.csv       # Cleaned & engineered Letterboxd dataset (712 rows)
│   ├── metacritic_raw.csv         # Raw Playwright Metacritic scrape output
│   └── letterboxd_enriched.csv    # Merged & feature-engineered dataset (712 rows)
├── notebooks/
│   └── Letterboxd_ML_Pipeline.ipynb
└── README.md
