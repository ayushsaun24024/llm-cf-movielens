from typing import Dict, List, Optional
import pandas as pd

from .data_loader import load_ratings, load_movies, load_users
from .genre_baseline import build_genre_baselines, get_genre_stats_for_movie
from .user_profiler import get_user_profile_or_new
from .prompt_builder import build_movie_rating_prompt, build_user_rating_prompt
from .llm_client import predict_with_llm

_ratings: Optional[pd.DataFrame] = None
_movies: Optional[pd.DataFrame] = None
_users: Optional[pd.DataFrame] = None
_genre_baselines: Optional[Dict] = None


def _init_data():
    global _ratings, _movies, _users, _genre_baselines
    if _ratings is None:
        _ratings = load_ratings()
        _movies = load_movies()
        _users = load_users()
        _genre_baselines = build_genre_baselines(_ratings, _movies)


def predict_movie_rating(
    movie_title: str,
    genres: List[str],
    early_reviews: List[str],
    extra_metadata: Optional[str] = None,
) -> Dict:
    _init_data()
    genre_stats = get_genre_stats_for_movie(genres, _genre_baselines)
    prompt = build_movie_rating_prompt(movie_title, genres, early_reviews, genre_stats, extra_metadata)
    result = predict_with_llm(prompt)
    result["genre_stats"] = genre_stats
    result["input_review_count"] = len(early_reviews)
    return result


def predict_user_rating(
    user_id: int,
    movie_title: str,
    genres: List[str],
    early_reviews: List[str],
    movie_predicted_rating: Optional[float] = None,
    extra_metadata: Optional[str] = None,
) -> Dict:
    _init_data()
    genre_stats = get_genre_stats_for_movie(genres, _genre_baselines)
    user_profile = get_user_profile_or_new(user_id, _ratings, _movies)

    if movie_predicted_rating is None:
        movie_result = predict_movie_rating(movie_title, genres, early_reviews, extra_metadata)
        movie_predicted_rating = movie_result["predicted_rating"]

    prompt = build_user_rating_prompt(
        movie_title, genres, early_reviews, genre_stats,
        movie_predicted_rating, user_profile, extra_metadata
    )
    result = predict_with_llm(prompt)
    result["user_profile_summary"] = {
        "user_id": user_id,
        "is_new_user": user_profile.get("is_new_user", False),
        "total_ratings": user_profile.get("total_ratings", 0),
        "avg_rating": user_profile.get("avg_rating"),
    }
    result["movie_predicted_rating"] = movie_predicted_rating
    return result


def get_known_user_ids() -> List[int]:
    _init_data()
    return sorted(_ratings["user_id"].unique().tolist())


def get_known_genres() -> List[str]:
    _init_data()
    all_genres = set()
    for genres in _movies["genres"]:
        all_genres.update(genres)
    return sorted(list(all_genres))
