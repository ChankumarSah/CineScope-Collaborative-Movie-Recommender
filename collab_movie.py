# app.py

import streamlit as st
import pandas as pd
import requests
import re
import joblib

# =========================
# 🔧 ARTIFACT CONFIG
# =========================
DF_PKL = "df_raw_collab.pkl"
USER_MOVIE_PKL = "user_movie_df.pkl"
TITLE_MOVIE_PKL = "title_movie_df.pkl"
MOVIEID_IMDB_PKL = "movieid_to_imdb.pkl"
VECTORS_PKL = "vectors_collab.pkl"
MODEL_COSINE_PKL = "model_cosine.pkl"
MODEL_EUCLIDEAN_PKL = "model_euclidean.pkl"
MODEL_MANHATTAN_PKL = "model_manhattan.pkl"

DEFAULT_OMDB_KEY = "e55d06d6"  # your OMDb API key
PLACEHOLDER_IMG = "https://via.placeholder.com/220x330?text=No+Poster"

APP_TITLE = "🎬 CineScope — Collaborative Movie Recommender"
OWNER_NAME = "Chandan Kumar Sah"
LINKEDIN_URL = "https://linkedin.com/in/chandan-kumar-sah-752803387"
GITHUB_URL = "https://github.com/ChankumarSah"

st.set_page_config(page_title=APP_TITLE, page_icon="🎬", layout="wide")

# =========================
# 🎨 THEMES
# =========================
THEMES = {
    "Midnight Galaxy": {
        "bg": "linear-gradient(180deg, #020617 0%, #020b3b 40%, #050018 100%)",
        "header": "linear-gradient(90deg, #020b3b 0%, #6A00FF 50%, #FF6B6B 100%)",
    },
    "Sunset Neon": {
        "bg": "linear-gradient(180deg, #1b0033 0%, #45108a 40%, #ff6b6b 100%)",
        "header": "linear-gradient(90deg, #ff8c00 0%, #ff4466 50%, #6A00FF 100%)",
    },
    "Ocean Blue": {
        "bg": "linear-gradient(180deg, #001f3f 0%, #003f7f 40%, #001a33 100%)",
        "header": "linear-gradient(90deg, #0077b6 0%, #00b4d8 50%, #90e0ef 100%)",
    },
}

# =========================
# 📥 SIDEBAR (THEME + ABOUT)
# =========================
with st.sidebar:
    st.markdown("## 🎬 About this App")
    st.write(
        """
        This application is a **user-based collaborative filtering movie recommender system**
        built using real user rating data.

        It analyzes the `movies_collaborative.csv` dataset to understand how different users
        rate movies, identifies users with **similar viewing preferences**, and recommends
        movies that those similar users enjoyed but the selected user has not yet rated.

        To make the experience more engaging, the app also fetches **movie posters in real time**
        from the IMDb database using the **OMDb API**, so each recommendation is shown with its poster.

        **Key features:**
        - User-based collaborative filtering using k-Nearest Neighbors (k-NN)  
        - Personalized recommendations based on similar users’ preferences  
        - Real-time movie posters via IMDb (OMDb API)  
        - Clean, interactive interface built with Streamlit  

        **How to use:**
        1. On the main page, pick a **demo User ID**  
        2. Select a **similarity type** and how many **similar users** to use  
        3. Choose how many **movies** you want  
        4. Click **“Show My Movie Recommendations”**  
        5. Scroll down to see posters and titles  
        """
    )

    st.markdown("---")
    st.markdown("## 🎨 Theme")
    theme_name = st.selectbox("Choose background style", list(THEMES.keys()), index=0)

    st.markdown("---")
    st.markdown("## 👨‍💻 Developer")
    st.write(f"**{OWNER_NAME}**")
    st.write("📧 irisblack0503@gmail.com")
    st.markdown(f"[LinkedIn]({LINKEDIN_URL}) • [GitHub]({GITHUB_URL})")

    st.markdown("---")
    st.caption("Tip: If posters are not loading, check that the OMDb API key is valid.")

# Get theme values
bg_gradient = THEMES[theme_name]["bg"]
header_gradient = THEMES[theme_name]["header"]

# =========================
# 🎨 GLOBAL CSS + HEADER
# =========================
css = f"""
<style>
.stApp {{
  background: {bg_gradient};
  color: #e6eef8;
  font-family: "Segoe UI", Roboto, Arial, sans-serif;
}}

/* Sidebar styling */
[data-testid="stSidebar"] > div:first-child {{
  background: radial-gradient(circle at top, rgba(15,23,42,0.95), rgba(15,23,42,0.98));
  color: #e5e7eb;
}}
[data-testid="stSidebar"] h1,
[data-testid="stSidebar"] h2,
[data-testid="stSidebar"] h3,
[data-testid="stSidebar"] p,
[data-testid="stSidebar"] span,
[data-testid="stSidebar"] label {{
  color: #e5e7eb !important;
}}
[data-testid="stSidebar"] a {{
  color: #f9fafb !important;
  text-decoration: none;
}}
[data-testid="stSidebar"] a:hover {{
  color: #fde68a !important;
}}

/* Header */
.app-header {{
  background: {header_gradient};
  padding: 24px 22px;
  border-radius: 14px;
  color: #fff;
  text-align: center;
  box-shadow: 0 12px 36px rgba(2,6,23,0.55);
  margin-bottom: 12px;
}}
.app-title {{ font-size: 32px; font-weight: 900; margin-bottom: 4px; }}
.app-sub {{ font-size: 14px; margin-top: 4px; font-weight: 600; color: rgba(255,255,255,0.90); }}
.gold-accent {{
  width: 86px; height: 5px; margin: 8px auto;
  border-radius: 999px;
  background: linear-gradient(90deg,#FFD27A,#C49A6C);
  box-shadow: 0 6px 18px rgba(255,210,122,0.18);
}}
.author-badge {{
  margin-top: 10px;
  padding: 6px 14px;
  background: rgba(0,0,0,0.25);
  border-radius: 999px;
  font-size: 13px;
  font-weight: 700;
  display: inline-block;
  color: #fff;
}}
.pill-links {{ margin-top: 10px; display:flex; justify-content:center; gap:10px; }}
.pill-links a {{
  background: rgba(0,0,0,0.25);
  padding:7px 14px;
  border-radius:999px;
  color:white !important;
  text-decoration:none;
  font-weight:600;
  font-size: 13px;
}}
.pill-links a:hover {{ background: rgba(0,0,0,0.40); }}
.card {{
  padding: 16px;
  border-radius: 14px;
  background: rgba(15,23,42,0.80);
  border: 1px solid rgba(148,163,184,0.30);
  box-shadow: 0 12px 30px rgba(15,23,42,0.75);
}}
img {{
  border-radius: 10px;
}}

/* Glassy select / dropdown styling */
.stSelectbox > div > div {{
  background: rgba(15,23,42,0.65) !important;
  border-radius: 12px !important;
  border: 1px solid rgba(148,163,184,0.6) !important;
}}
.stSelectbox label {{
  font-weight: 600;
  color: #ffffff !important;
}}
.stSelectbox div[data-baseweb="select"] * {{
  color: #ffffff !important;
}}

/* Text input styling (for OMDb key) */
.stTextInput > div > div {{
  background: rgba(15,23,42,0.65) !important;
  border-radius: 12px !important;
  border: 1px solid rgba(148,163,184,0.6) !important;
}}
.stTextInput label {{
  font-weight: 600;
  color: #ffffff !important;
}}
.stTextInput input {{
  color: #ffffff !important;
  background: transparent !important;
}}

/* Recommend button */
div.stButton > button {{
    background: linear-gradient(90deg, #ff9800, #f44336);
    color: #ffffff !important;
    padding: 12px 20px;
    border-radius: 14px;
    font-size: 16px;
    font-weight: 800;
    border: 2px solid rgba(255,255,255,0.85);
    text-shadow: 0 1px 2px rgba(0,0,0,0.7);
    box-shadow: 0 10px 28px rgba(255,140,0,0.45);
    transition: all 0.2s ease-in-out;
}}
div.stButton > button:hover {{
    transform: translateY(-2px);
    box-shadow: 0 14px 34px rgba(255,68,102,0.65);
}}
</style>
"""
st.markdown(css, unsafe_allow_html=True)

header_html = f"""
<div class="app-header">
  <div class="app-title">{APP_TITLE}</div>
  <div class="gold-accent"></div>
  <div class="app-sub">
    Pick a demo user, choose a similarity type, and we’ll suggest movies that similar people enjoyed — with posters and titles.
  </div>
  <div class="author-badge">👨‍💻 {OWNER_NAME}</div>
  <div class="pill-links">
    <a href="{LINKEDIN_URL}" target="_blank">🔗 LinkedIn</a>
    <a href="{GITHUB_URL}" target="_blank">💻 GitHub</a>
  </div>
</div>
"""
st.markdown(header_html, unsafe_allow_html=True)

# =========================
# 🔄 LOAD ARTIFACTS
# =========================
@st.cache_data
def load_df(path: str):
    return joblib.load(path)

@st.cache_data
def load_user_movie(path: str):
    return joblib.load(path)

@st.cache_data
def load_title_movie(path: str):
    return joblib.load(path)

@st.cache_data
def load_movieid_to_imdb(path: str):
    return joblib.load(path)

@st.cache_data
def load_vectors(path: str):
    return joblib.load(path)

@st.cache_resource
def load_model_for_metric(metric: str):
    if metric == "cosine":
        path = MODEL_COSINE_PKL
    elif metric == "euclidean":
        path = MODEL_EUCLIDEAN_PKL
    else:
        path = MODEL_MANHATTAN_PKL
    return joblib.load(path)

try:
    df_raw = load_df(DF_PKL)
    user_movie_df = load_user_movie(USER_MOVIE_PKL)
    title_movie_df = load_title_movie(TITLE_MOVIE_PKL)
    movieid_to_imdb = load_movieid_to_imdb(MOVIEID_IMDB_PKL)
    vectors = load_vectors(VECTORS_PKL)
    data_loaded = True
except Exception as e:
    st.error(f"❌ Failed to load model artifacts.\n\nError: {e}")
    data_loaded = False

# =========================
# 🎬 OMDb POSTER FETCH
# =========================
@st.cache_data
def clean_title_for_omdb(title: str) -> str:
    return re.sub(r"\s*\(\d{4}\)$", "", title).strip()

@st.cache_data
def fetch_poster(imdb_id, title: str, api_key: str):
    # 1) Try IMDb ID
    if imdb_id is not None:
        imdb_id_str = str(imdb_id).strip()
        if imdb_id_str:
            try:
                url = f"https://www.omdbapi.com/?i={imdb_id_str}&apikey={api_key}"
                r = requests.get(url, timeout=8)
                data = r.json()
                if data.get("Response") == "True" and data.get("Poster") not in (None, "N/A"):
                    return data["Poster"]
            except Exception:
                pass

    # 2) Fallback by title
    try:
        clean_title = clean_title_for_omdb(title)
        params = {"t": clean_title, "apikey": api_key}
        url = "https://www.omdbapi.com/"
        r = requests.get(url, params=params, timeout=8)
        data = r.json()
        if data.get("Response") == "True" and data.get("Poster") not in (None, "N/A"):
            return data["Poster"]
    except Exception:
        pass

    return PLACEHOLDER_IMG

# =========================
# 🎯 COLLAB RECOMMENDER
# =========================
def recommend_for_user(
    target_user_id: int,
    user_movie_df: pd.DataFrame,
    title_movie_df: pd.DataFrame,
    movieid_to_imdb,
    model,
    vectors,
    n_neighbors: int = 6,
    n_recommendations: int = 8
):
    if target_user_id not in user_movie_df.index:
        return []

    if n_neighbors < 2:
        n_neighbors = 2

    target_pos = user_movie_df.index.get_loc(target_user_id)
    target_vector = vectors[target_pos].reshape(1, -1)

    distances, indices = model.kneighbors(target_vector, n_neighbors=n_neighbors)

    neighbor_positions = indices[0][1:]
    neighbor_distances = distances[0][1:]

    target_ratings = user_movie_df.loc[target_user_id]
    candidate_scores = pd.Series(dtype=float)

    for pos, dist in zip(neighbor_positions, neighbor_distances):
        neighbor_ratings = user_movie_df.iloc[pos]
        mask = (neighbor_ratings > 0) & (target_ratings == 0)
        scores = neighbor_ratings[mask] / (1.0 + dist)
        candidate_scores = candidate_scores.add(scores, fill_value=0.0)

    if candidate_scores.empty:
        return []

    top_movie_ids = (
        candidate_scores
        .sort_values(ascending=False)
        .head(n_recommendations)
        .index
    )

    recs = []
    for mid in top_movie_ids:
        match = title_movie_df[title_movie_df["movieId"] == mid]
        if not match.empty:
            title = match.index[0]
        else:
            title = "(Title not found)"

        imdb_id = None
        if movieid_to_imdb is not None:
            imdb_id = movieid_to_imdb.get(int(mid))

        recs.append(
            {
                "movieId": int(mid),
                "title": title,
                "imdb_id": imdb_id,
            }
        )

    return recs

# =========================
# 🧠 MAIN PAGE
# =========================
if data_loaded:
    st.markdown("### 🤖 How this recommendation system works")
    st.markdown(
        """
        This system suggests movies by learning from the preferences of **similar users**.

        Behind the scenes:

        - We use a precomputed **User × Movie rating matrix**.  
        - For the selected user, we identify **other users with similar taste** using your chosen similarity:
          **cosine**, **euclidean**, or **manhattan** (k-Nearest Neighbors).  
        - Movies liked by those similar users — but **not yet watched or rated** by the selected user — are shortlisted.  
        - Finally, we fetch **movie posters from IMDb (via the OMDb API)** to make the recommendations visual and fun.  
        """
    )

    st.markdown("---")

    with st.container():
        col_left, col_right = st.columns([2, 1])

        with col_left:
            st.markdown("### 👣 Step 1: Choose demo user & settings")

            all_users = sorted(user_movie_df.index.tolist())
            selected_user = st.selectbox(
                "👤 Select Demo User ID",
                all_users,
                index=0,
                help="Pick any user from the dataset to see what they would be recommended."
            )

            similarity_label = st.selectbox(
                "📐 Select Similarity Type",
                [
                    "Cosine similarity (recommended)",
                    "Euclidean distance",
                    "Manhattan distance (L1)"
                ],
                index=0,
                help="Cosine is usually best for rating patterns."
            )

            if similarity_label.startswith("Cosine"):
                metric = "cosine"
            elif similarity_label.startswith("Euclidean"):
                metric = "euclidean"
            else:
                metric = "manhattan"

            neighbors_choice = st.selectbox(
                "👥 Number of Similar Users to Consider",
                list(range(2, 21)),
                index=3,
                help="More similar users = more stable recommendations, but slightly slower."
            )

            num_recs = st.selectbox(
                "🎞 Number of Recommended Movies",
                list(range(2, 21)),
                index=6,
                help="How many movies to show in the result list."
            )

            st.markdown("### 🔑 OMDb API Key (for posters)")
            api_key = st.text_input(
                "You can keep the default or paste your own key",
                value=DEFAULT_OMDB_KEY,
                type="password"
            )

        with col_right:
            st.markdown("### 📊 Quick stats", help="Overview of the ratings dataset")
            st.markdown('<div class="card">', unsafe_allow_html=True)
            st.write(f"👤 **Users:** {df_raw['userId'].nunique()}")
            st.write(f"🎞 **Movies:** {df_raw['movieId'].nunique()}")
            st.write(f"⭐ **Ratings:** {len(df_raw)}")
            st.write(f"🧮 **Similarity:** {similarity_label}")
            st.write(f"🎨 **Current theme:** {theme_name}")
            st.markdown("</div>", unsafe_allow_html=True)

    st.markdown("---")

    model = load_model_for_metric(metric)

    st.markdown("### 🎥 Your Personalized Movie Recommendations")
    st.write(
        "Click the button below to see movies that **similar users** enjoyed. "
        "We’ll also show you their posters."
    )

    if st.button("🎬 Show My Movie Recommendations"):
        with st.spinner("Finding similar users and preparing your movie list..."):
            recs = recommend_for_user(
                target_user_id=selected_user,
                user_movie_df=user_movie_df,
                title_movie_df=title_movie_df,
                movieid_to_imdb=movieid_to_imdb,
                model=model,
                vectors=vectors,
                n_neighbors=neighbors_choice,
                n_recommendations=num_recs
            )

        if not recs:
            st.warning("No recommendations available for this user.")
        else:
            st.success(f"Here are {len(recs)} movies you might like 🎥")
            cols = st.columns(4)
            for i, rec in enumerate(recs):
                title = rec["title"]
                imdb_id = rec["imdb_id"]
                poster_url = fetch_poster(imdb_id, title, api_key)

                with cols[i % 4]:
                    st.image(poster_url, width=180)
                    st.write(f"**{title}**")

    st.markdown("---")
    st.caption(
        "For a normal user: pick a demo User ID, choose similarity & numbers from the dropdowns, "
        "and click the big button to see your recommendations. ✨"
    )
