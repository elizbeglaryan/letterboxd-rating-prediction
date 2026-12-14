# letterboxd-rating-prediction

## Predicting Letterboxd Movie Ratings Using Machine Learning

### Overview

This project predicts average movie ratings (1.0–5.0 scale) on Letterboxd and identifies the primary drivers of audience reception using supervised regression models trained on 712 rated films collected via the Wikidata SPARQL API and Letterboxd web scraping (from 1,200 scraped titles).

### Pipeline & Methodology

* **Data Collection & Cleaning:** Two-stage acquisition (Wikidata SPARQL API + BeautifulSoup scraping), deduplication, and removal of unrated titles (missing ratings or engagement counts), yielding 712 clean records.
* **Unsupervised Segmentation:** K-Means clustering ($k = 3$) and 2D PCA projection identifying distinct film archetypes.
* **Feature Engineering:** `review_to_rating_ratio`, `film_age`, `log_rating_count`, `country_count`, `is_english_country`, `genre_count`, and top-10 one-hot genre indicators.
* **Models Evaluated (5-Fold CV):** Linear Regression, Ridge Regression, KNN Regressor, SVR (RBF), and Random Forest Regressor.

### Key Results

* **Best Model:** Random Forest Regressor (**Test $R^2$ = 0.4318**, **Test RMSE = 0.3992**, **Test MAE = 0.2884**).
* **Top Predictors:** `log_rating_count`, `runtime_mins`, `film_age`, `review_to_rating_ratio`, `genre_Horror`, and `genre_Drama`[cite: 2, 3].
