import sys
import os
import random
import json

from dotenv import load_dotenv
load_dotenv()

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.data_loader import load_ratings, load_movies
from src.predictor import predict_user_rating
from src.evaluator import build_evaluation_report

SAMPLE_SIZE = 10
SEED = 42

SYNTHETIC_REVIEWS = [
    "Great movie with excellent storytelling.",
    "Mediocre plot but decent acting.",
    "Loved the visuals, story was lacking.",
    "A masterpiece of modern cinema.",
    "Slow pacing but rewarding ending.",
]


def run():
    random.seed(SEED)
    ratings = load_ratings()
    movies = load_movies()

    test_sample = ratings.sample(n=SAMPLE_SIZE, random_state=SEED)
    results = []

    for _, row in test_sample.iterrows():
        user_id = int(row["user_id"])
        movie_id = int(row["movie_id"])
        actual_rating = float(row["rating"])

        movie_row = movies[movies["movie_id"] == movie_id]
        if movie_row.empty:
            continue

        title = movie_row.iloc[0]["title"]
        genres = movie_row.iloc[0]["genres"]

        try:
            pred = predict_user_rating(user_id, title, genres, SYNTHETIC_REVIEWS)
            results.append({
                "user_id": user_id,
                "movie_id": movie_id,
                "movie_title": title,
                "actual": actual_rating,
                "predicted": pred["predicted_rating"],
                "confidence": pred["confidence"],
                "user_type": pred.get("user_type", "veteran_user"),
                "genre_alignment": pred.get("genre_alignment", "unknown"),
            })
            print(f"[{len(results)}/{SAMPLE_SIZE}] User {user_id} | {title} | Actual: {actual_rating} | Predicted: {pred['predicted_rating']}")
        except Exception as e:
            print(f"Skipped User {user_id} / Movie {movie_id}: {e}")

    report = build_evaluation_report(results)
    print("\n===== EVALUATION REPORT =====")
    print(json.dumps(report, indent=2))

    output_path = os.path.join(os.path.dirname(__file__), "results.json")
    with open(output_path, "w") as f:
        json.dump({"report": report, "details": results}, f, indent=2)
    print(f"\nFull results saved to {output_path}")


if __name__ == "__main__":
    run()
