import os
import gradio as gr
from src.predictor import (
    predict_movie_rating,
    predict_user_rating,
    get_known_user_ids,
    get_known_genres,
)

from dotenv import load_dotenv
load_dotenv()

SAMPLE_REVIEWS = (
    "Absolutely stunning visuals and a gripping storyline.\n"
    "The pacing felt slow in the second act but overall enjoyable.\n"
    "Best film of the year, loved every minute.\n"
    "Predictable plot but great performances by the cast.\n"
    "Not what I expected but pleasantly surprised."
)


def _parse_reviews(text: str):
    return [r.strip() for r in text.strip().split("\n") if r.strip()]


def _parse_genres(text: str):
    return [g.strip() for g in text.strip().split(",") if g.strip()]


def predict_movie(movie_title, genres_text, reviews_text, extra_meta):
    if not movie_title.strip():
        return "❌ Please enter a movie title.", ""
    genres = _parse_genres(genres_text)
    reviews = _parse_reviews(reviews_text)
    if not genres:
        return "❌ Please enter at least one genre.", ""
    try:
        result = predict_movie_rating(movie_title, genres, reviews, extra_meta or None)
        stars = "⭐" * round(result["predicted_rating"])
        output = (
            f"### 🎬 {movie_title}\n\n"
            f"**Predicted Global Rating:** {result['predicted_rating']} / 5.0  {stars}\n\n"
            f"**Confidence:** {result['confidence'].upper()}\n\n"
            f"**Reviews Analyzed:** {result['input_review_count']}\n\n"
            f"**Genre Weighted Baseline:** {result['genre_stats']['weighted_mean']}\n\n"
            f"---\n\n"
            f"### 🧠 LLM Reasoning\n\n{result['reasoning']}"
        )
        return output, str(result["predicted_rating"])
    except Exception as e:
        return f"❌ Error: {str(e)}", ""


def predict_user(user_id_text, movie_title, genres_text, reviews_text, movie_rating_cache, extra_meta):
    if not movie_title.strip():
        return "❌ Please predict movie rating first or enter movie title."
    if not user_id_text.strip():
        return "❌ Please enter a User ID."
    genres = _parse_genres(genres_text)
    reviews = _parse_reviews(reviews_text)
    try:
        user_id = int(user_id_text.strip())
    except ValueError:
        return "❌ User ID must be a number. Use an integer (e.g., 1, 42, 999)."
    try:
        movie_pred = float(movie_rating_cache) if movie_rating_cache else None
        result = predict_user_rating(user_id, movie_title, genres, reviews, movie_pred, extra_meta or None)
        profile = result["user_profile_summary"]
        user_label = "🆕 New User" if profile["is_new_user"] else f"🎖️ Veteran ({profile['total_ratings']} ratings)"
        stars = "⭐" * round(result["predicted_rating"])
        alignment = result.get("genre_alignment", "N/A")
        output = (
            f"### 👤 User {user_id}  |  {user_label}\n\n"
            f"**Movie:** {movie_title}\n\n"
            f"**Predicted User Rating:** {result['predicted_rating']} / 5.0  {stars}\n\n"
            f"**Confidence:** {result['confidence'].upper()}\n\n"
            f"**Genre Alignment:** {alignment.upper()}\n\n"
            f"**Movie Global Prediction:** {result['movie_predicted_rating']} / 5.0\n\n"
            f"---\n\n"
            f"### 🧠 LLM Reasoning\n\n{result['reasoning']}"
        )
        return output
    except Exception as e:
        return f"❌ Error: {str(e)}"


def build_ui():
    known_genres = get_known_genres()
    genre_hint = ", ".join(known_genres[:10]) + "..."

    with gr.Blocks(title="LLM-CF MovieLens Predictor", theme=gr.themes.Soft()) as demo:
        gr.Markdown(
            """
# 🎬 LLM-Augmented Collaborative Filtering
### Movie & User Rating Predictor — MovieLens 100K
Predict ratings for **new movies** using early user reviews + historical genre baselines,
then estimate how a **specific user** (new or veteran) would rate it.
"""
        )

        with gr.Row():
            with gr.Column(scale=1):
                gr.Markdown("## 📥 Movie Input")
                movie_title = gr.Textbox(label="Movie Title", placeholder="e.g. Dune Part 3")
                genres_input = gr.Textbox(
                    label=f"Genres (comma-separated)",
                    placeholder=f"e.g. SciFi, Adventure, Drama\nKnown: {genre_hint}",
                )
                reviews_input = gr.Textbox(
                    label="Early User Reviews (one per line)",
                    lines=8,
                    placeholder=SAMPLE_REVIEWS,
                )
                extra_meta = gr.Textbox(
                    label="Additional Metadata (optional)",
                    placeholder="Director: Christopher Nolan, Budget: $200M, Runtime: 160 min",
                )
                btn_movie = gr.Button("🔮 Predict Movie Rating", variant="primary")

            with gr.Column(scale=1):
                gr.Markdown("## 🎯 Movie Rating Result")
                movie_output = gr.Markdown()
                movie_rating_cache = gr.Textbox(visible=False)

        gr.Markdown("---")

        with gr.Row():
            with gr.Column(scale=1):
                gr.Markdown("## 👤 User Rating Prediction")
                user_id_input = gr.Textbox(
                    label="User ID",
                    placeholder="Enter integer (1–943 = veteran, >943 = new user)",
                )
                gr.Markdown(
                    "_Veteran users (ID 1–943) have rating history in MovieLens 100K. "
                    "Any other ID is treated as a new/cold-start user._"
                )
                btn_user = gr.Button("🎯 Predict User Rating", variant="secondary")

            with gr.Column(scale=1):
                gr.Markdown("## 🧠 User Rating Result")
                user_output = gr.Markdown()

        btn_movie.click(
            predict_movie,
            inputs=[movie_title, genres_input, reviews_input, extra_meta],
            outputs=[movie_output, movie_rating_cache],
        )
        btn_user.click(
            predict_user,
            inputs=[user_id_input, movie_title, genres_input, reviews_input, movie_rating_cache, extra_meta],
            outputs=[user_output],
        )

        gr.Markdown(
            """
---
**Model:** GPT-4.1 mini  |  **Dataset:** MovieLens 100K (100K ratings, 943 users, 1682 movies)  
**Cold-start handling:** New users (no history) get genre-signal-based predictions with explicit uncertainty flags.
"""
        )
    return demo


if __name__ == "__main__":
    demo = build_ui()
    demo.launch()
