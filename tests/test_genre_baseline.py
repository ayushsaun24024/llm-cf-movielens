import pandas as pd
from src.genre_baseline import build_genre_baselines, get_genre_stats_for_movie


def _make_data():
    ratings = pd.DataFrame({
        "user_id": [1, 1, 2, 2, 3],
        "movie_id": [1, 2, 1, 3, 2],
        "rating": [4, 3, 5, 2, 4],
    })
    movies = pd.DataFrame({
        "movie_id": [1, 2, 3],
        "title": ["A", "B", "C"],
        "genres": [["Action", "Drama"], ["Comedy"], ["Drama"]],
    })
    return ratings, movies


def test_build_genre_baselines():
    ratings, movies = _make_data()
    baselines = build_genre_baselines(ratings, movies)
    assert "Action" in baselines
    assert "Drama" in baselines
    assert "Comedy" in baselines
    assert baselines["Comedy"]["count"] == 2


def test_get_genre_stats_known():
    ratings, movies = _make_data()
    baselines = build_genre_baselines(ratings, movies)
    stats = get_genre_stats_for_movie(["Action", "Drama"], baselines)
    assert "weighted_mean" in stats
    assert 1.0 <= stats["weighted_mean"] <= 5.0


def test_get_genre_stats_unknown():
    ratings, movies = _make_data()
    baselines = build_genre_baselines(ratings, movies)
    stats = get_genre_stats_for_movie(["SciFi"], baselines)
    assert "weighted_mean" in stats
