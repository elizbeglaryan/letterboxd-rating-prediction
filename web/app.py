from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
import streamlit as st

st.set_page_config(
    page_title="Letterboxd Film Rating Predictor",
    page_icon="🎬",
    layout="wide",
)

TOP_10_GENRES = [
    "Drama",
    "Comedy",
    "Thriller",
    "Action",
    "Adventure",
    "Romance",
    "Crime",
    "Science Fiction",
    "Horror",
    "Mystery",
]

FEATURE_COLS = [
    "runtime_mins",
    "review_to_rating_ratio",
    "film_age",
    "log_rating_count",
    "country_count",
    "is_english_country",
    "genre_count",
    "has_metacritic",
    "metascore_5",
    "user_score_5",
    "critic_user_gap",
] + [f"genre_{g.replace(' ', '_')}" for g in TOP_10_GENRES]

DATA_PATH = Path(__file__).parent.parent / "data" / "letterboxd_enriched.csv"


@st.cache_resource
def load_and_train():
  df = pd.read_csv(DATA_PATH).copy()

  # Ensure engineered features exist cleanly
  if "review_to_rating_ratio" not in df.columns:
    df["review_to_rating_ratio"] = df["review_count"] / df[
        "rating_count"
    ].clip(lower=1)
  if "film_age" not in df.columns:
    df["film_age"] = 2026 - df["year"]
  if "log_rating_count" not in df.columns:
    df["log_rating_count"] = np.log1p(df["rating_count"])
  if "country_count" not in df.columns:
    df["country_count"] = (
        df["countries"]
        .fillna("")
        .apply(lambda x: len([c for c in str(x).split(",") if c.strip()]))
    )
  if "is_english_country" not in df.columns:
    eng = {"USA", "UK", "Canada", "Australia", "New Zealand"}
    df["is_english_country"] = (
        df["countries"]
        .fillna("")
        .apply(lambda x: int(any(c.strip() in eng for c in str(x).split(","))))
    )
  if "genre_count" not in df.columns:
    df["genre_count"] = (
        df["genres"]
        .fillna("")
        .apply(lambda x: len([g for g in str(x).split(",") if g.strip()]))
    )

  med_meta_5 = (
      df.loc[df["has_metacritic"] == 1, "metascore_5"].median()
      if "metascore_5" in df.columns
      else 3.5
  )
  med_user_5 = (
      df.loc[df["has_metacritic"] == 1, "user_score_5"].median()
      if "user_score_5" in df.columns
      else 3.65
  )

  df["metascore_5"] = df["metascore_5"].fillna(med_meta_5)
  df["user_score_5"] = df["user_score_5"].fillna(med_user_5)
  if "critic_user_gap" not in df.columns:
    df["critic_user_gap"] = df["metascore_5"] - df["user_score_5"]

  for g in TOP_10_GENRES:
    col = f"genre_{g.replace(' ', '_')}"
    if col not in df.columns:
      df[col] = (
          df["genres"].fillna("").apply(lambda x: int(g in str(x))).astype(int)
      )

  X = df[FEATURE_COLS].fillna(0)
  y = df["average_rating"]

  model = RandomForestRegressor(
      n_estimators=300,
      max_depth=12,
      min_samples_leaf=2,
      random_state=42,
      n_jobs=-1,
  )
  model.fit(X, y)
  return model, df, med_meta_5 * 20.0, med_user_5 * 2.0


model, df_enriched, med_metascore, med_user_score = load_and_train()

st.title("🎬 Letterboxd Film Rating Prediction & Cross-Platform Analysis")
st.markdown(
    "Predicting Letterboxd community scores (`0.5–5.0`) using an enriched"
    " **712-film** dataset unified from **Letterboxd** and **Metacritic**."
)

tab1, tab2, tab3 = st.tabs([
    "🔮 What-If Rating Simulator",
    "📊 6-Model Benchmark & Insights",
    "🎞️ Explore 712 Films",
])

# --- TAB 1: LIVE SIMULATOR ---
with tab1:
  st.subheader("Predict a Hypothetical Film's Letterboxd Score")
  col1, col2 = st.columns(2)

  with col1:
    runtime_mins = st.slider("Runtime (minutes)", 60, 220, 125, step=5)
    release_year = st.slider("Release Year", 1950, 2026, 2024, step=1)
    expected_ratings = st.slider(
        "Expected Letterboxd Ratings", 500, 500000, 45000, step=2500
    )
    expected_reviews = st.slider(
        "Expected Written Reviews", 50, 100000, 8000, step=500
    )
    country_count = st.slider("Co-Production Countries", 1, 6, 2, step=1)
    is_english = st.checkbox(
        "English-Language Origin (US/UK/CA/AU/NZ)", value=True
    )

  with col2:
    selected_genres = st.multiselect(
        "Genres",
        options=TOP_10_GENRES,
        default=["Drama", "Thriller"],
    )
    has_mc = st.checkbox("Include Metacritic Scores", value=True)
    if has_mc:
      metascore = st.slider("Metacritic Metascore (0–100)", 0, 100, 74, step=1)
      user_score = st.slider(
          "Metacritic User Score (0.0–10.0)", 0.0, 10.0, 7.6, step=0.1
      )
    else:
      metascore = med_metascore
      user_score = med_user_score

  metascore_5 = metascore / 20.0
  user_score_5 = user_score / 2.0
  row = {
      "runtime_mins": runtime_mins,
      "review_to_rating_ratio": expected_reviews / max(expected_ratings, 1),
      "film_age": 2026 - release_year,
      "log_rating_count": np.log1p(expected_ratings),
      "country_count": country_count,
      "is_english_country": int(is_english),
      "genre_count": len(selected_genres),
      "has_metacritic": int(has_mc),
      "metascore_5": metascore_5,
      "user_score_5": user_score_5,
      "critic_user_gap": metascore_5 - user_score_5,
  }
  for g in TOP_10_GENRES:
    row[f"genre_{g.replace(' ', '_')}"] = 1 if g in selected_genres else 0

  input_df = pd.DataFrame([row])[FEATURE_COLS]
  pred_rating = model.predict(input_df)[0]

  st.divider()
  m1, m2, m3 = st.columns(3)
  m1.metric("Predicted Letterboxd Rating", f"{pred_rating:.2f} / 5.00")
  m2.metric(
      "Critic–Audience Gap",
      f"{row['critic_user_gap']:+.2f} pts" if has_mc else "N/A (Imputed)",
  )
  tier = (
      "🌟 Critically Acclaimed (Top ~15%)"
      if pred_rating >= 3.7
      else (
          "👍 Well-Received (Above Average)"
          if pred_rating >= 3.2
          else "🍿 Mixed / Niche Reception"
      )
  )
  m3.metric("Reception Tier", tier)

# --- TAB 2: BENCHMARK & FEATURE IMPORTANCE ---
with tab2:
  st.subheader("Enriched Dataset 6-Model Benchmark (Test Set, n = 107)")
  benchmark_df = pd.DataFrame([
      {
          "Model": "Random Forest (Tuned)",
          "Test MAE": 0.2816,
          "Test RMSE": 0.3938,
          "Test R²": 0.4471,
      },
      {
          "Model": "Ridge Regression",
          "Test MAE": 0.2971,
          "Test RMSE": 0.4222,
          "Test R²": 0.3644,
      },
      {
          "Model": "Linear Regression",
          "Test MAE": 0.2977,
          "Test RMSE": 0.4231,
          "Test R²": 0.3617,
      },
      {
          "Model": "KNN Regressor",
          "Test MAE": 0.3103,
          "Test RMSE": 0.4299,
          "Test R²": 0.3412,
      },
      {
          "Model": "SVR (RBF)",
          "Test MAE": 0.3005,
          "Test RMSE": 0.4329,
          "Test R²": 0.3319,
      },
      {
          "Model": "Neural Network (MLP)",
          "Test MAE": 0.3328,
          "Test RMSE": 0.4571,
          "Test R²": 0.2551,
      },
  ])
  st.dataframe(benchmark_df, width="stretch", hide_index=True)
  st.info(
      "**Key Takeaway:** On the Metacritic-matched test subset (`n = 32`), "
      "Random Forest achieves **Test R² = 0.5563**, while `MLPRegressor`"
      " underperforms on small tabular data (`n = 712`) due to overfitting."
  )

  st.subheader("Top 10 Random Forest Feature Importances")
  imp_series = (
      pd.Series(model.feature_importances_, index=FEATURE_COLS)
      .sort_values(ascending=False)
      .head(10)
  )
  st.bar_chart(imp_series)

# --- TAB 3: DATASET EXPLORER ---
with tab3:
  st.subheader("Browse Enriched Dataset (712 Films)")
  query = st.text_input("Search by film title or director:", "")
  only_matched = st.checkbox("Show only Metacritic-matched films (234 films)")

  filtered = df_enriched.copy()
  if only_matched:
    filtered = filtered[filtered["has_metacritic"] == 1]
  if query:
    mask = filtered["title"].str.contains(
        query, case=False, na=False
    ) | filtered["directors"].str.contains(query, case=False, na=False)
    filtered = filtered[mask]

  display_cols = [
      c
      for c in [
          "title",
          "year",
          "directors",
          "genres",
          "runtime_mins",
          "rating_count",
          "average_rating",
          "metascore_5",
          "user_score_5",
          "critic_user_gap",
      ]
      if c in filtered.columns
  ]
  st.dataframe(filtered[display_cols], width="stretch", hide_index=True)
