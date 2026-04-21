import pandas as pd
import numpy as np
from typing import Optional, Dict


def build_user_profile(user_id: int, ratings: pd.DataFrame, movies: pd.DataFrame) -> Optional[Dict]:
    user_ratings = ratings[ratings["user_id"] == user_id]
    if user_ratings.empty:
        return None

    merged = user_ratings.merge(movies[["movie_id", "title", "genres"]], on="movie_id")
    merged_exploded = merged.explode("genres")

    genre_stats = (
        merged_exploded.groupby("genres")["rating"]
        .agg(mean="mean", count="count")
        .sort_values("mean", ascending=False)
        .reset_index()
    )

    top_genres = genre_stats.head(3)[["genres", "mean", "count"]].to_dict(orient="records")
    bottom_genres = genre_stats.tail(2)[["genres", "mean", "count"]].to_dict(orient="records")

    top_rated = (
        merged.sort_values("rating", ascending=False)
        .head(5)[["title", "rating", "genres"]]
        .to_dict(orient="records")
    )
    low_rated = (
        merged.sort_values("rating")
        .head(3)[["title", "rating", "genres"]]
        .to_dict(orient="records")
    )

    return {
        "user_id": user_id,
        "total_ratings": len(user_ratings),
        "avg_rating": round(float(user_ratings["rating"].mean()), 3),
        "rating_std": round(float(user_ratings["rating"].std()), 3),
        "top_genres": top_genres,
        "disliked_genres": bottom_genres,
        "top_rated_movies": top_rated,
        "low_rated_movies": low_rated,
        "is_new_user": False,
    }


def get_user_profile_or_new(user_id: int, ratings: pd.DataFrame, movies: pd.DataFrame) -> Dict:
    profile = build_user_profile(user_id, ratings, movies)
    if profile is None:
        return {
            "user_id": user_id,
            "total_ratings": 0,
            "is_new_user": True,
        }
    return profile
