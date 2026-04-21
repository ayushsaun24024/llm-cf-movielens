# 🎬 LLM-Augmented Collaborative Filtering for MovieLens 100K

> **Subject:** Collaborative Filtering  
> **Project:** Use an LLM to generate ratings for the MovieLens 100K dataset  
> **Model:** GPT-4.1 mini (OpenAI)  
> **Dataset:** [MovieLens 100K](https://grouplens.org/datasets/movielens/100k/) — 100,000 ratings from 943 users on 1,682 movies

---

## 📌 Project Idea

Standard collaborative filtering breaks down in two scenarios:

1. **New movies** — no ratings exist yet, so matrix factorization has nothing to work with  
2. **New users** — no rating history means no neighbourhood to compute similarity from

This project uses **GPT-4.1 mini as a reasoning engine** to bridge this cold-start gap by synthesising:
- 🗣️ Early user reviews (free-text, 100–1000 reviews)
- 📊 Historical genre baselines computed from MovieLens 100K
- 👤 User taste profiles (for veteran users)

The LLM outputs a **predicted rating + confidence band + chain-of-thought reasoning** explaining every prediction.

---

## 🏗️ Project Structure

```
llm-cf-movielens/
├── app.py                    # Gradio web interface (HuggingFace Spaces entry point)
├── requirements.txt
├── .env.example              # Template for local API key setup
├── .gitignore
│
├── src/
│   ├── __init__.py
│   ├── data_loader.py        # Download + parse MovieLens 100K
│   ├── genre_baseline.py     # Compute per-genre rating statistics
│   ├── user_profiler.py      # Build user taste profiles from history
│   ├── prompt_builder.py     # Assemble LLM prompts from context layers
│   ├── llm_client.py         # OpenAI API wrapper (GPT-4.1 mini)
│   ├── predictor.py          # Orchestrator: movie & user prediction pipelines
│   └── evaluator.py          # MAE, RMSE, coverage, cold-start metrics
│
├── evaluation/
│   └── run_evaluation.py     # Batch evaluation against held-out MovieLens samples
│
├── tests/
│   ├── test_genre_baseline.py
│   ├── test_user_profiler.py
│   └── test_evaluator.py
│
└── data/                     # Auto-created at runtime (gitignored)
    └── ml-100k/              # Downloaded automatically on first run
```

---

## ⚙️ How It Works

### Two-Stage Prediction Pipeline

```
Movie Metadata + Early Reviews + Genre Baselines
            │
            ▼
    [Stage 1] Movie Global Rating Prediction
    GPT-4.1 mini reasons over:
      • Review sentiment & themes
      • Genre historical averages from ML-100K
      • Conflicting signals
            │
            ▼
    Predicted Global Rating + Confidence + Reasoning
            │
            ▼
    [Stage 2] User-Specific Rating Prediction
    GPT-4.1 mini additionally considers:
      • User's top/bottom genres (veteran) OR cold-start flag (new)
      • Movies user rated highly vs poorly
      • Genre alignment with this movie
            │
            ▼
    Personalised Rating + Confidence + Reasoning + Genre Alignment
```

### Edge Cases Handled

| Scenario | Behaviour |
|---|---|
| **New movie + veteran user** | Full user history used; genre deviation flagged |
| **New movie + new user** | Prediction based on global signals only; confidence set to `low` |
| **Genre mismatch** | LLM explicitly notes when user dislikes the movie's genre |
| **Conflicting signals** | Positive reviews but poor genre baseline → reasoned compromise |
| **Very few reviews** | LLM flags insufficient sample; widens confidence band |
| **Unknown genres** | Falls back to global mean across all genres |

---

## 🚀 Running Locally

### 1. Clone the repository

```bash
git clone https://github.com/your-username/llm-cf-movielens.git
cd llm-cf-movielens
```

### 2. Create a virtual environment

```bash
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### 3. Set up your API key

```bash
cp .env.example .env
# Edit .env and paste your OpenAI API key
```

```env
OPENAI_API_KEY=sk-your-key-here
```

Then load it before running:

```bash
export $(cat .env | xargs)       # Linux/macOS
```

Or use `python-dotenv` — add this at the top of any script:

```python
from dotenv import load_dotenv
load_dotenv()
```

### 4. Run the Gradio app

```bash
python app.py
```

The dataset is **downloaded automatically** on first run (~5 MB from GroupLens).

### 5. Run tests

```bash
pytest tests/ -v
```

### 6. Run batch evaluation

```bash
python evaluation/run_evaluation.py
```

Results are saved to `evaluation/results.json`.

---

## 🤗 Deploying to HuggingFace Spaces

1. Create a new Space at [huggingface.co/spaces](https://huggingface.co/spaces) with **Gradio** SDK
2. Push this repository to the Space
3. In your Space → **Settings** → **Variables and Secrets** → click **New Secret**
   - Key: `OPENAI_API_KEY`
   - Value: `sk-your-key-here`
4. The app reads the key via `os.environ.get("OPENAI_API_KEY")` — it is **never in the code or logs**
5. The Space will auto-restart and be publicly accessible

> ⚠️ **Never commit your `.env` file or hardcode the API key.** The `.gitignore` blocks `.env` from being pushed.

---

## 📊 Evaluation Metrics

| Metric | Description |
|---|---|
| **MAE** | Mean Absolute Error — average prediction error in rating units |
| **RMSE** | Root Mean Squared Error — penalises large misses more heavily |
| **Coverage** | % of user-movie pairs for which a prediction was generated |
| **Cold-start MAE** | MAE split separately for new users vs veteran users |
| **Confidence Calibration** | Whether `low` confidence predictions have higher actual error |

### Sample Report Structure

```json
{
  "overall":        { "mae": 0.72, "rmse": 0.91, "count": 30 },
  "new_users":      { "mae": 1.10, "rmse": 1.32, "count": 5  },
  "veteran_users":  { "mae": 0.61, "rmse": 0.78, "count": 25 }
}
```

---

## 🔑 Environment Variables

| Variable | Required | Description |
|---|---|---|
| `OPENAI_API_KEY` | ✅ Yes | Your OpenAI API key for GPT-4.1 mini |

---

## 💡 Design Decisions

- **GPT-4.1 mini** is used for cost efficiency ($0.40/M input tokens) with a 1M token context window — sufficient for batching many reviews
- **Structured JSON output** is enforced via prompt instruction + regex extraction for robustness
- **Data is downloaded at runtime** — no binary data files are committed to the repo
- **Modular architecture** — each module has a single responsibility; swap the LLM client or data source without touching the rest
- **No vector databases or embeddings** — the entire reasoning happens in-context, keeping the stack simple and reproducible

---

## 🧩 Modules Overview

| Module | Responsibility |
|---|---|
| `data_loader.py` | Download, unzip, and parse MovieLens 100K files |
| `genre_baseline.py` | Compute weighted genre-level rating statistics |
| `user_profiler.py` | Build structured user taste profiles from rating history |
| `prompt_builder.py` | Assemble context-aware prompts for movie and user prediction |
| `llm_client.py` | Thin wrapper around OpenAI chat completions with JSON parsing |
| `predictor.py` | Orchestrate both prediction modes; cache dataset in memory |
| `evaluator.py` | Compute MAE, RMSE, coverage; split by user type |
| `app.py` | Gradio UI wiring all modules together |

---

## 📚 References

- Harper, F. M., & Konstan, J. A. (2015). [The MovieLens Datasets](https://dl.acm.org/doi/10.1145/2827872). ACM TIIS.
- OpenAI. (2025). [GPT-4.1 model family](https://openai.com/index/gpt-4-1/)
- Lika, B. et al. (2014). Facing the cold start problem in recommender systems. *Expert Systems with Applications*.

---

## 📄 License

MIT License. See [LICENSE](LICENSE) for details.
