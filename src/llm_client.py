import os
import json
import re
from openai import OpenAI
from typing import Dict

MODEL = "gpt-4.1-mini"


def _get_client() -> OpenAI:
    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        raise EnvironmentError("OPENAI_API_KEY not found in environment variables.")
    return OpenAI(api_key=api_key)


def _extract_json(text: str) -> Dict:
    match = re.search(r"\{[\s\S]*\}", text)
    if not match:
        raise ValueError(f"No JSON object found in LLM response: {text[:200]}")
    return json.loads(match.group())


def predict_with_llm(prompt: str, temperature: float = 0.3) -> Dict:
    client = _get_client()
    response = client.chat.completions.create(
        model=MODEL,
        messages=[{"role": "user", "content": prompt}],
        temperature=temperature,
        max_tokens=800,
    )
    raw = response.choices[0].message.content.strip()
    result = _extract_json(raw)
    result["predicted_rating"] = round(float(result["predicted_rating"]), 2)
    result["predicted_rating"] = max(1.0, min(5.0, result["predicted_rating"]))
    return result
