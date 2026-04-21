import os
import zipfile
import urllib.request
import pandas as pd
import numpy as np

MOVIELENS_URL = "https://files.grouplens.org/datasets/movielens/ml-100k.zip"
DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "data")


def _ensure_dataset():
    zip_path = os.path.join(DATA_DIR, "ml-100k.zip")
    extracted_path = os.path.join(DATA_DIR, "ml-100k")
    if not os.path.exists(extracted_path):
        os.makedirs(DATA_DIR, exist_ok=True)
        if not os.path.exists(zip_path):
            urllib.request.urlretrieve(MOVIELENS_URL, zip_path)
        with zipfile.ZipFile(zip_path, "r") as z:
            z.extractall(DATA_DIR)
    return extracted_path


def load_ratings() -> pd.DataFrame:
    path = _ensure_dataset()
    cols = ["user_id", "movie_id", "rating", "timestamp"]
    df = pd.read_csv(os.path.join(path, "u.data"), sep="\t", names=cols)
    return df


def load_movies() -> pd.DataFrame:
    path = _ensure_dataset()
    genre_cols = [
        "unknown", "Action", "Adventure", "Animation", "Children",
        "Comedy", "Crime", "Documentary", "Drama", "Fantasy",
        "FilmNoir", "Horror", "Musical", "Mystery", "Romance",
        "SciFi", "Thriller", "War", "Western",
    ]
    cols = ["movie_id", "title", "release_date", "video_release_date", "imdb_url"] + genre_cols
    df = pd.read_csv(
        os.path.join(path, "u.item"),
        sep="|",
        names=cols,
        encoding="latin-1",
    )
    df["genres"] = df[genre_cols].apply(
        lambda row: [g for g, v in zip(genre_cols, row) if v == 1], axis=1
    )
    return df[["movie_id", "title", "release_date", "genres"]]


def load_users() -> pd.DataFrame:
    path = _ensure_dataset()
    cols = ["user_id", "age", "gender", "occupation", "zip_code"]
    return pd.read_csv(os.path.join(path, "u.user"), sep="|", names=cols)
