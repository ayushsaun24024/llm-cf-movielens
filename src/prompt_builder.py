import json
from typing import Dict, List, Optional


def _truncate_reviews(reviews: List[str], max_reviews: int = 20, max_chars: int = 80) -> List[str]:
    truncated = [r[:max_chars] + "..." if len(r) > max_chars else r for r in reviews[:max_reviews]]
    return truncated


def build_movie_rating_prompt(
    movie_title: str,
    genres: List[str],
    early_reviews: List[str],
    genre_stats: Dict,
    extra_metadata: Optional[str] = None,
) -> str:
    reviews_block = "\n".join(
        [f"  - \"{r}\"" for r in _truncate_reviews(early_reviews)]
    ) or "  No early reviews provided."

    genre_block = json.dumps(genre_stats["genres"], indent=2)

    meta_block = f"\n[ADDITIONAL METADATA]\n{extra_metadata}" if extra_metadata else ""

    prompt = f"""You are an expert movie rating analyst. Predict the global average rating for a new movie.

[MOVIE]
Title: {movie_title}
Genres: {", ".join(genres)}
{meta_block}

[EARLY USER REVIEWS - {len(early_reviews)} reviews]
{reviews_block}

[HISTORICAL GENRE BASELINES from MovieLens 100K]
Genre Stats:
{genre_block}
Overall Weighted Mean for this genre mix: {genre_stats["weighted_mean"]}

[TASK]
Predict the global average rating this movie will receive on a 1.0 to 5.0 scale.
Consider:
1. Sentiment and themes in early reviews
2. Historical genre performance
3. Any conflicting signals between review sentiment and genre baseline
4. Review volume (low volume = lower confidence)

Return ONLY valid JSON in this exact format:
{{
  "predicted_rating": <float between 1.0 and 5.0>,
  "confidence": "<high|medium|low>",
  "reasoning": "<detailed explanation of your prediction logic>"
}}"""
    return prompt


def build_user_rating_prompt(
    movie_title: str,
    genres: List[str],
    early_reviews: List[str],
    genre_stats: Dict,
    movie_predicted_rating: float,
    user_profile: Dict,
    extra_metadata: Optional[str] = None,
) -> str:
    reviews_block = "\n".join(
        [f"  - \"{r}\"" for r in _truncate_reviews(early_reviews, max_reviews=10)]
    ) or "  No early reviews provided."

    meta_block = f"\n[ADDITIONAL METADATA]\n{extra_metadata}" if extra_metadata else ""

    if user_profile.get("is_new_user"):
        user_block = f"""[USER PROFILE - User ID: {user_profile["user_id"]}]
Status: NEW USER (no rating history available)
Note: No historical preferences exist. Base prediction on movie signals only."""
    else:
        top_genres_str = ", ".join(
            [f"{g['genres']} (avg {g['mean']:.1f}, {g['count']} ratings)" for g in user_profile.get("top_genres", [])]
        )
        disliked_str = ", ".join(
            [f"{g['genres']} (avg {g['mean']:.1f})" for g in user_profile.get("disliked_genres", [])]
        )
        top_movies_str = "\n".join(
            [f"  - {m['title']}: {m['rating']}/5" for m in user_profile.get("top_rated_movies", [])]
        )
        low_movies_str = "\n".join(
            [f"  - {m['title']}: {m['rating']}/5" for m in user_profile.get("low_rated_movies", [])]
        )

        user_block = f"""[USER PROFILE - User ID: {user_profile["user_id"]}]
Status: VETERAN USER ({user_profile["total_ratings"]} ratings)
Overall Average Rating: {user_profile["avg_rating"]} (std: {user_profile["rating_std"]})
Loved Genres: {top_genres_str}
Disliked Genres: {disliked_str}
Top Rated Movies:
{top_movies_str}
Low Rated Movies:
{low_movies_str}"""

    prompt = f"""You are an expert personalized movie rating predictor. Predict how a specific user will rate a new movie.

[MOVIE]
Title: {movie_title}
Genres: {", ".join(genres)}
Global Predicted Rating: {movie_predicted_rating}/5.0
{meta_block}

[EARLY USER REVIEWS - Sample]
{reviews_block}

[GENRE BASELINES]
Weighted Mean: {genre_stats["weighted_mean"]}

{user_block}

[TASK]
Predict this specific user's personal rating for "{movie_title}" on a 1.0 to 5.0 scale.
Consider:
1. User's historical genre preferences vs this movie's genres (if veteran)
2. Whether movie signals align with what this user typically enjoys
3. If new user, rely on global signals with explicit uncertainty
4. Flag any conflicting signals (e.g., user loves genre but reviews suggest poor execution)

Return ONLY valid JSON in this exact format:
{{
  "predicted_rating": <float between 1.0 and 5.0>,
  "confidence": "<high|medium|low>",
  "reasoning": "<detailed personalized explanation>",
  "user_type": "<new_user|veteran_user>",
  "genre_alignment": "<strong|moderate|weak|unknown>"
}}"""
    return prompt
