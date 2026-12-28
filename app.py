"""
CineVault Movie Recommender - Streamlit app
Author: Elsa Nartey
Data: MovieLens ml-latest-small, GroupLens Research (Harper & Konstan, 2015)

Pick a movie and get 10 recommendations from one of three approaches:
  - Hybrid (default): item-based collaborative filtering, falling back to
    content-based filtering for movies with too few ratings
  - Collaborative filtering only
  - Content-based (genres) only
Plus a "Top 10 for new members" list using the IMDb weighted rating.
"""

import numpy as np
import pandas as pd
import streamlit as st
from scipy.sparse import csr_matrix
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity

st.set_page_config(page_title="CineVault Recommender", page_icon="🎬", layout="centered")


# ---------------------------------------------------------------- data + models
@st.cache_data
def load_data():
    movies = pd.read_csv("data/movies_clean.csv")
    ratings = pd.read_csv("data/ratings_clean.csv")
    movies["genres"] = movies["genres"].fillna("")
    return movies, ratings


@st.cache_resource
def build_models():
    movies, ratings = load_data()

    # Movie statistics
    stats = ratings.groupby("movieId")["rating"].agg(n_ratings="count", avg_rating="mean")
    movies = movies.merge(stats, left_on="movieId", right_index=True, how="left")
    movies["n_ratings"] = movies["n_ratings"].fillna(0).astype(int)
    movies = movies.reset_index(drop=True)

    # Popularity model (IMDb weighted rating)
    C = ratings["rating"].mean()
    m = stats["n_ratings"].quantile(0.90)
    popular = movies[movies["n_ratings"] >= m].copy()
    v, R = popular["n_ratings"], popular["avg_rating"]
    popular["weighted_score"] = (v / (v + m)) * R + (m / (v + m)) * C
    popular = popular.sort_values("weighted_score", ascending=False)

    # Content-based model (genres)
    genre_text = movies["genres"].str.replace("|", " ", regex=False)
    cv = CountVectorizer(token_pattern=r"[^ ]+", binary=True, lowercase=True)
    genre_matrix = cv.fit_transform(genre_text)

    # Item-based collaborative filtering (mean-centred ratings)
    keep_ids = stats.index[stats["n_ratings"] >= m]
    cf = ratings[ratings["movieId"].isin(keep_ids)].copy()
    cf["centred"] = cf["rating"] - cf.groupby("userId")["rating"].transform("mean")
    item_user = cf.pivot_table(index="movieId", columns="userId", values="centred").fillna(0)
    item_sim = pd.DataFrame(cosine_similarity(csr_matrix(item_user.values)),
                            index=item_user.index, columns=item_user.index)

    return movies, popular, genre_matrix, item_sim, m


movies, popular, genre_matrix, item_sim, MIN_RATINGS = build_models()


def recommend_content(idx, n=10):
    scores = cosine_similarity(genre_matrix[idx], genre_matrix).ravel()
    res = movies.assign(similarity=scores).drop(index=idx)
    return res.sort_values(["similarity", "n_ratings"], ascending=False).head(n)


def recommend_collab(idx, n=10):
    movie_id = movies.loc[idx, "movieId"]
    scores = item_sim[movie_id].drop(movie_id).sort_values(ascending=False).head(n)
    res = movies.set_index("movieId").loc[scores.index].reset_index()
    res["similarity"] = scores.values
    return res


def show_table(df):
    out = df[["title", "genres", "similarity", "n_ratings", "avg_rating"]].copy()
    out["genres"] = out["genres"].str.replace("|", ", ", regex=False)
    out["avg_rating"] = out["avg_rating"].round(2)
    out["similarity"] = out["similarity"].round(3)
    out.index = range(1, len(out) + 1)
    out.columns = ["Title", "Genres", "Similarity", "No. of ratings", "Avg rating"]
    st.dataframe(out, width="stretch")


# ---------------------------------------------------------------- page
st.title("🎬 CineVault Movie Recommender")
st.caption("Stream more. Search less.")

tab1, tab2, tab3 = st.tabs(["Because you watched…", "Top 10 for new members", "About"])

with tab1:
    titles = movies.sort_values("n_ratings", ascending=False)["title"].tolist()
    choice = st.selectbox("Pick a movie you liked", titles, index=0,
                          help="Start typing to search. Movies are listed by popularity.")
    method = st.radio("Recommendation method",
                      ["Hybrid (recommended)", "Collaborative filtering", "Content-based (genres)"],
                      horizontal=True)

    idx = movies.index[movies["title"] == choice][0]
    row = movies.loc[idx]
    st.markdown(f"**{row['title']}** · {row['genres'].replace('|', ', ') or 'No genres listed'} · "
                f"{row['n_ratings']} ratings")

    has_cf = row["movieId"] in item_sim.index

    if method == "Content-based (genres)":
        st.subheader("Movies with similar genres")
        show_table(recommend_content(idx))
    elif method == "Collaborative filtering" and not has_cf:
        st.warning(f"This movie has fewer than {MIN_RATINGS:.0f} ratings, so collaborative "
                   "filtering can't be used. Try the Hybrid or Content-based method.")
    elif has_cf:
        st.subheader("Members who liked this also liked")
        show_table(recommend_collab(idx))
    else:
        st.info(f"This movie has fewer than {MIN_RATINGS:.0f} ratings, so these "
                "recommendations are based on genres instead.")
        st.subheader("Movies with similar genres")
        show_table(recommend_content(idx))

with tab2:
    st.subheader("Top 10 for brand-new members")
    st.write("Ranked by the IMDb weighted rating, which balances a movie's average rating "
             f"with how many people rated it (minimum {MIN_RATINGS:.0f} ratings).")
    top = popular.head(10)[["title", "genres", "n_ratings", "avg_rating", "weighted_score"]].copy()
    top["genres"] = top["genres"].str.replace("|", ", ", regex=False)
    top[["avg_rating", "weighted_score"]] = top[["avg_rating", "weighted_score"]].round(2)
    top.index = range(1, 11)
    top.columns = ["Title", "Genres", "No. of ratings", "Avg rating", "Weighted score"]
    st.dataframe(top, width="stretch")

with tab3:
    st.markdown(f"""
**How it works**
- **Collaborative filtering:** movies are similar if the *same members* rated them in a
  similar way (adjusted cosine similarity on mean-centred ratings). Used for the
  {len(item_sim):,} movies with at least {MIN_RATINGS:.0f} ratings.
- **Content-based:** movies are similar if they share the same genres (cosine similarity).
  Works for all {len(movies):,} movies.
- **Hybrid:** uses collaborative filtering when possible, and content-based otherwise.
- **Top 10 for new members:** IMDb weighted rating, for members with no viewing history.

**Data:** MovieLens *ml-latest-small* (100,836 ratings, 610 users, 9,742 movies),
GroupLens Research (Harper & Konstan, 2015).

Built by Elsa Nartey as part of the 10Alytics Machine Learning capstone.
""")
