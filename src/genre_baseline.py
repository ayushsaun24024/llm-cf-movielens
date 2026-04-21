import pandas as pd
import numpy as np
from typing import Dict, List


def build_genre_baselines(ratings: pd.DataFrame, movies: pd.DataFrame) -> Dict[str, dict]:
    merged = ratings.merge(movies[["movie_id", "genres"]], on="movie_id")
    merged = merged.explode("genres")
    stats = (
        merged.groupby("genres")["rating"]
        .agg(mean="mean", std="std", count="count")
        .reset_index()
    )
    return {
        row["genres"]: {
            "mean": round(row["mean"], 3),
            "std": round(row["std"], 3),
            "count": int(row["count"]),
        }
        for _, row in stats.iterrows()
    }


def get_genre_stats_for_movie(genres: List[str], baselines: Dict[str, dict]) -> Dict:
    relevant = {g: baselines[g] for g in genres if g in baselines}
    if not relevant:
        all_means = [v["mean"] for v in baselines.values()]
        return {"genres": {}, "weighted_mean": round(float(np.mean(all_means)), 3)}
    weighted_mean = np.average(
        [v["mean"] for v in relevant.values()],
        weights=[v["count"] for v in relevant.values()],
    )
    return {"genres": relevant, "weighted_mean": round(float(weighted_mean), 3)}
