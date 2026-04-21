import pandas as pd
from src.user_profiler import get_user_profile_or_new


def _make_data():
    ratings = pd.DataFrame({
        "user_id": [1, 1, 1, 2],
        "movie_id": [1, 2, 3, 1],
        "rating": [5, 3, 4, 2],
        "timestamp": [0, 0, 0, 0],
    })
    movies = pd.DataFrame({
        "movie_id": [1, 2, 3],
        "title": ["Movie A", "Movie B", "Movie C"],
        "genres": [["Action"], ["Comedy"], ["Action", "Drama"]],
    })
    return ratings, movies


def test_veteran_user():
    ratings, movies = _make_data()
    profile = get_user_profile_or_new(1, ratings, movies)
    assert profile["is_new_user"] is False
    assert profile["total_ratings"] == 3
    assert "top_genres" in profile


def test_new_user():
    ratings, movies = _make_data()
    profile = get_user_profile_or_new(9999, ratings, movies)
    assert profile["is_new_user"] is True
    assert profile["total_ratings"] == 0
