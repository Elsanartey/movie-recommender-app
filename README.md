# 🎬 CineVault Movie Recommendation System

A movie recommender built for **CineVault**, a fictional subscription streaming platform. It compares three approaches (popularity-based, content-based and item-based collaborative filtering) and runs as an interactive **Streamlit app**: pick a movie and get 10 recommendations.

**🔗 Live app:** https://cinevault-recommender.streamlit.app

**🎥 Video walkthrough:** https://drive.google.com/file/d/1bFA1L989o7OaatoeuTTSqNL-x306G48T/view?usp=sharing

---

## 1. The business problem

CineVault's catalogue has nearly 10,000 titles, but every member sees the same home page of new releases. As a result:
- members with different tastes get identical suggestions,
- a handful of popular titles get most of the attention while thousands go unwatched, and
- new members with no history get no guidance at all.

**Goal:** turn member ratings into a personalised "Because you watched…" experience, plus strong default suggestions for brand-new members.

## 2. Data

MovieLens **ml-latest-small**: 100,836 ratings (0.5–5.0 stars) from 610 users on 9,742 movies, collected between 1996 and 2018.

| File | Used for |
|---|---|
| `movies.csv` | movieId, title (with year), pipe-separated genres |
| `ratings.csv` | userId, movieId, rating, timestamp |

**Data cleaning:**
- **5 duplicate titles** (the same film under two movieIds) were merged into one ID, giving **9,737 unique movies**. Where a user had rated both versions, their ratings were averaged and rounded to the nearest half-star (100,832 ratings).
- 11 titles had trailing spaces; **13 have no release year**; **34 have no genres listed**.
- No missing values or duplicate user–movie ratings.

## 3. Key findings (exploratory analysis)

| Question | Finding |
|---|---|
| Do members rate generously or harshly? | **Generously.** Mean and median are 3.5, the most common rating is 4.0, and 48% of ratings are 4★ or higher. |
| Are the most-rated and highest-rated movies the same? | **No.** Only *The Shawshank Redemption* is in both Top 10s. **296 movies have a "perfect" 5.0 average, all with only 1–2 ratings.** |
| Which genres dominate, and which are rated best? | **Drama** (~4,360 movies) and **Comedy** (~3,750) dominate. Niche genres score highest (**Film-Noir 3.92**, War 3.81, Documentary 3.80); **Horror is lowest (3.26)**. |
| How many ratings does a typical movie get? | **Median 3.** 35% of movies have only 1 rating and 77% have fewer than 10. The **top 10% of movies receive 60% of all ratings** (strong popularity bias and a long tail). |
| How sparse is the data? | The user–item matrix is **98.3% empty**. |

## 4. The three recommenders

### 4.1 Popularity-based (for brand-new members)
Ranks movies with the **IMDb weighted rating**, which balances a movie's average rating (R) with its number of ratings (v):

`WR = v/(v+m) × R + m/(v+m) × C`

where **C = 3.50** (overall mean) and **m = 27** (90th percentile of rating counts); 976 movies qualify.
**Top 3:** *The Shawshank Redemption* (4.36), *The Godfather*, *Fight Club*.

### 4.2 Content-based filtering (genres + cosine similarity)
Each movie becomes a 19-dimensional binary genre vector, and cosine similarity finds movies with the same genres. Ties are broken by number of ratings.
- ✅ Works for **all 9,737 movies**, including unrated and long-tail titles.
- ⚠️ Can't judge quality, and many matches score exactly 1.0 (e.g. *Johnny Mnemonic* is recommended for *The Matrix*).

### 4.3 Item-based collaborative filtering (user–item matrix + cosine similarity)
Two movies are similar if the **same users rated them in a similar way**.
- Ratings are **mean-centred per user** (adjusted cosine), which corrects for generous vs harsh raters.
- Only movies with **27+ ratings** (976 movies) are included, to avoid noisy similarities.
- ✅ Captures taste and quality, and gives more diverse results (e.g. *The Matrix* → *Fight Club*, *Memento*, *Die Hard*).
- ⚠️ Covers only ~10% of the catalogue.

### 4.4 Do the models agree?
Across the 50 most-rated movies, the content-based and collaborative Top 10s share only **0.54 titles on average**, and **58% share none**. CF recommendations have an average genre similarity of only **0.46**, so members' tastes cross genre boundaries.

## 5. Recommendation: a hybrid approach

| Situation | Model used |
|---|---|
| Brand-new member, no history | Popularity (weighted rating) |
| Movie with 27+ ratings | Item-based collaborative filtering |
| Long-tail movie (fewer than 27 ratings) | Content-based (genres) |

The Streamlit app implements this hybrid as its default method.

## 6. The app

| Hybrid (collaborative) | Content-based |
|---|---|
| ![Hybrid](screenshots/app_hybrid.png) | ![Content](screenshots/app_content.png) |

| Fallback for a long-tail movie | Top 10 for new members |
|---|---|
| ![Fallback](screenshots/app_fallback.png) | ![Top 10](screenshots/app_top10.png) |

## 7. Repository structure

```
movie-recommender-app/
├── app.py                    # Streamlit app
├── movie_recommender.ipynb   # Full analysis notebook
├── requirements.txt          # Python packages for the app
├── data/
│   ├── movies_clean.csv      # Cleaned movies (exported from the notebook)
│   └── ratings_clean.csv     # Cleaned ratings (exported from the notebook)
└── screenshots/
```

## 8. How to run locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

To re-run the notebook, download **ml-latest-small** from the [GroupLens MovieLens page](https://grouplens.org/datasets/movielens/) and unzip it into a folder called `ml-latest-small/` next to the notebook.

## 9. Limitations and next steps

- **Popularity bias:** CF tends to recommend well-known titles (e.g. *Star Wars*) for many different movies.
- **Small dataset:** 610 users, all with 20+ ratings, so there are no true cold-start users to test on.
- **Not formally evaluated:** next steps are a train/test split with precision@10 and recall@10, and comparison with **matrix factorisation (SVD)**.
- **Richer content features:** add user tags (`tags.csv`) and release year to the content model, and movie posters via the TMDB IDs in `links.csv`.

## 10. Tools

Python · pandas · NumPy · scikit-learn · SciPy · Matplotlib · Jupyter Notebook · Streamlit

---

**Dataset:** GroupLens (Harper & Konstan, 2015). F. Maxwell Harper and Joseph A. Konstan. 2015. *The MovieLens Datasets: History and Context.* ACM Transactions on Interactive Intelligent Systems (TiiS) 5, 4: 19:1–19:19.

**Author:** Elsa Nartey, 10Alytics Machine Learning capstone.
