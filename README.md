** Filmytics **
# Letterboxd Film Rating Prediction & Cross-Platform Reception Analysis

An end-to-end machine learning, data engineering, and web deployment project built on real-world film metadata scraped without official APIs. It combines **Wikidata SPARQL** queries, static **JSON-LD + BeautifulSoup** scraping from Letterboxd, and headless browser automation via **Playwright** on Metacritic to predict Letterboxd community ratings (`average_rating`, `0.5–5.0` scale), segment films into behavioral archetypes, compare cinephile versus critic/mainstream reception, and serve live predictions through an interactive **Streamlit** web application.

**Authors:** Eliz Beglaryan & Karmen Asatryan  
**Supervisors:** Varazdat Avetisyan, Varuzhan Baghdasaryan  
**Course:** Machine Learning, French University in Armenia (UFAR), 2026–2027  
**Repository:** [github.com/elizbeglaryan/letterboxd-rating-prediction](https://github.com/elizbeglaryan/letterboxd-rating-prediction)  
**Data Collected:** December 2026  

---

## Problem Statement
Film reception is fragmented across platforms with different audiences, rating scales, and web architectures. Professional critics on Metacritic, mainstream users, and cinephiles on Letterboxd often disagree sharply on the same movie. Because neither Letterboxd nor Metacritic provides a simple open API for this kind of combined dataset, collecting clean, aligned cross-platform data is a real data-engineering challenge—especially when dealing with dynamic browser rendering, partial coverage across platforms, and ambiguous short or numeric film titles.

## Objective
* Build a reproducible, end-to-end dataset of real-world films (released 1970 onward) combining **Wikidata**, **Letterboxd**, and **Metacritic** without relying on pre-made Kaggle CSVs.
* Predict **Letterboxd community ratings** (`average_rating`, `0.5–5.0` scale) from objective metadata, user engagement signals, and cross-platform critic/audience scores.
* Segment films into interpretable archetypes using unsupervised learning (**K-Means** and **PCA**) and quantify critic-vs.-audience disagreement (`critic_user_gap`).
* Compare **six regression models** honestly under leak-free cross-validation and deploy the best model as an interactive **Streamlit** web application for live testing.

## Solution
We built a fully modular, reproducible pipeline spanning data engineering, machine learning, and deployment:
1. **Multi-source data collection:** Queried the **Wikidata SPARQL API** (`P6127`) for `1,200` Letterboxd film slugs, scraped static **JSON-LD + BeautifulSoup** metadata from Letterboxd (`data/letterboxd_raw.csv`), and automated **Playwright (Chromium)** to collect Metacritic critic and user scores (`data/metacritic_raw.csv`) with slug validation (`is_valid_slug_match`) to eliminate false substring matches.
2. **Reproducible cleaning & enrichment:** Audited and cleaned the dataset down to `712` rated films, engineered log-scaled engagement, temporal, co-production, and top-10 genre features (`data/letterboxd_clean.csv`), and left-joined `234` verified Metacritic matches (`data/letterboxd_enriched.csv`) so zero rows were lost. A `RUN_SCRAPER = False` flag lets evaluators reproduce every result in Google Colab from saved CSVs.
3. **Evaluation & comparison:** Benchmarked **Random Forest**, **Ridge Regression**, **Linear Regression**, **KNN**, **SVR (RBF)**, and **MLPRegressor** using a strict train/validation/test split (`498 / 107 / 107`, `random_state=42`) with training-only `StandardScaler`. **Random Forest (Tuned)** performed best overall (**Test R² = 0.4471**, **RMSE = 0.3938**, **MAE = 0.2816**), reaching **Test R² = 0.5563** on the Metacritic-matched test subset (`n = 32`).
4. **Interactive deployment:** Packaged the tuned Random Forest pipeline and metadata into `web/letterboxd_rf_bundle.joblib` and built both an in-notebook `ipywidgets` simulator and a standalone **Streamlit** web app (`web/app.py`) for real-time predictions.

## What We Built & Engineering Story

Rather than downloading a ready-made Kaggle CSV, we built the entire dataset, machine learning workflow, and deployment layer from scratch. This gave us full control over data quality, feature design, and reproducibility—and forced us to solve real-world data engineering problems along the way.

### 1. Solving the Data Collection Challenge
Film data does not live in one clean place:
* **Finding real films:** We queried the **Wikidata SPARQL API** (`P31 = wd:Q11424`, `P6127` Letterboxd ID, release year ≥ 1970) to gather 1,200 distinct, authentic Letterboxd film slugs.
* **Static scraping on Letterboxd:** Using `requests` and `BeautifulSoup`, we extracted embedded **JSON-LD** metadata plus HTML fallback fields (`title`, `year`, `runtime_mins`, `directors`, `genres`, `countries`, `rating_count`, `review_count`, and `average_rating`). To avoid overloading the server or losing progress, we added a browser `User-Agent`, polite request delays (`0.8s`), and checkpoint CSV saves every 100 rows.
* **Dynamic browser automation on Metacritic:** Because Metacritic relies on dynamic rendering and bot protection, standard `requests` scraping was not enough. We built an asynchronous **Playwright (Chromium)** scraper that searches each cleaned film, parses both critic (`metascore`) and audience (`user_score`) ratings, and validates title/year and URL slugs (`is_valid_slug_match`) to eliminate false substring matches (especially for short numeric film titles like *1*, *10*, or *13*).
* **Reproducibility in Colab:** To make sure evaluators can run the entire notebook effortlessly without needing Playwright installed or waiting for live scraping, we added a global `RUN_SCRAPER = False` toggle that loads the saved datasets straight from Google Drive (`DATA_DIR`).

### 2. Data Quality, Cleaning & Feature Engineering
Auditing the `1,200` raw films revealed that **`454` rows (`37.83%`)** lacked rating/review counts (unrated or obscure entries). We dropped incomplete target rows to produce a clean core dataset (`712` films in the final benchmark, zero missing values after imputation). From raw text and counts, we engineered:
* **Scale-stabilized engagement features:** `log_rating_count` and `log_review_count` (using `log1p`) to handle extreme right-skew between niche indie films and global blockbusters.
* **Behavioral & temporal signals:** `review_to_rating_ratio` (capturing how polarizing or discussion-heavy a film is), `film_age` (relative to 2026), `country_count` (international co-productions), `is_english_country` (USA, UK, Canada, Australia, New Zealand), and `genre_count`.
* **Genre representation:** One-hot encoded binary indicators (`0/1`) for the top 10 most frequent genres (`Drama`, `Comedy`, `Thriller`, `Action`, `Horror`, `Romance`, `Crime`, `Adventure`, `Science Fiction`, `Mystery`).
* **Cross-platform Metacritic features:** Left-joined `234` verified Metacritic matches onto all `712` films so no rows were lost, flagged matched records with `has_metacritic`, imputed missing scores with training medians, normalized scores to Letterboxd's `0–5` scale (`metascore_5`, `user_score_5`), and computed `critic_user_gap` to measure critic-vs.-audience disagreement.

### 3. Exploratory Analysis & Unsupervised Archetypes
Before training supervised models, we explored how Letterboxd ratings behave (`Mean = 3.17`), compared genre distributions, examined **Survivorship Bias** (older films that remain widely rated today tend to have higher average ratings than recent releases), and checked feature correlations. Using `StandardScaler`, **K-Means (`k=3`)**, and **2D PCA** (`PC1 = 31.0%`, `PC2 = 24.9%`), we segmented the dataset into three distinct film archetypes based on popularity, age, runtime, and engagement.

### 4. Leak-Free Modeling, Tuning & Diagnostics
We split the dataset deterministically (`random_state=42`: `498` train, `107` validation, `107` test) and fit `StandardScaler` strictly on the training set for scale-sensitive models to prevent data leakage. We trained and compared **six regression models** across two stages (17-feature baseline vs. enriched Metacritic dataset):
* **Random Forest (Tuned)** consistently led all models, improving from `Test R² = 0.4318` (`RMSE = 0.3992`) on the baseline to **`Test R² = 0.4471`** (`RMSE = 0.3938`, `MAE = 0.2816`) overall—and jumping to **`Test R² = 0.5563`** on the Metacritic-matched test subset (`n = 32`).
* **Linear models** (`Ridge` and `Linear Regression`) provided strong, interpretable baselines (`R² ≈ 0.36`), while **KNN** and **SVR (RBF)** trailed slightly (`R² ≈ 0.33–0.34`).
* **Neural Network (`MLPRegressor`)** with `(32, 16)` hidden units, `relu` activation, and `alpha=1.0` regularization achieved `Test R² = 0.2551`, confirming a classic ML lesson: on small tabular datasets (`~500` training rows), regularized tree ensembles generalize better than dense neural networks.

### 5. Interactive Simulators & Web Deployment (`web/`)
To turn our model from a static notebook into an interactive tool for live demonstrations and defense Q&A:
* **Inside the Notebook:** An `ipywidgets` **"What If..." simulator** (`predict_hypothetical_movie`) lets anyone tweak runtime, release year, expected ratings/reviews, co-production count, English-speaking origin, and genres to observe real-time prediction shifts.
* **Standalone Web App (`web/app.py`):** We exported the best cross-validated Random Forest estimator and all required inference metadata (`feature_cols`, `top_10_genres`, `median_metascore`, `median_user_score`) into `web/letterboxd_rf_bundle.joblib`, and built a **Streamlit** web interface so users can test real or hypothetical films—with optional Metacritic critic/user scores—directly in their browser.

## 🌐 Live Demo

[![Open in Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://letterboxd-rating-prediction.streamlit.app)

Try the deployed web app here: **[https://letterboxd-rating-prediction.streamlit.app](https://letterboxd-rating-prediction.streamlit.app)**
