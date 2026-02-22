"""Gemini-powered fake-news analysis."""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field

import google.generativeai as genai

from config import GEMINI_API_KEY, AVAILABLE_MODELS, DEFAULT_MODEL, MAX_ARTICLE_CHARS

_FALLBACK_MODELS = AVAILABLE_MODELS

_SYSTEM_PROMPT = (
    "You are an expert fact-checker. Analyse the given news article and decide "
    "whether it is REAL or FAKE.\n\n"
    "Consider: writing style, source attribution, logical consistency, emotional "
    "manipulation, factual plausibility, grammar, and verifiable facts.\n\n"
    "Respond ONLY with valid JSON (no markdown fences):\n"
    '{"label":"FAKE or REAL","confidence":0.0-1.0,'
    '"reasoning":"2-3 sentence explanation",'
    '"red_flags":["..."],"credibility_indicators":["..."],'
    '"suggestion":"reader advice"}'
)


@dataclass
class GeminiVerdict:
    label: str
    confidence: float
    reasoning: str
    red_flags: list[str] = field(default_factory=list)
    credibility_indicators: list[str] = field(default_factory=list)
    suggestion: str = ""


def _call_with_retry(prompt, key, models=None, retries=2, wait=5.0):
    """Call Gemini, retrying on 429 and falling back through model list."""
    models = models or _FALLBACK_MODELS
    last_err = None

    for name in models:
        genai.configure(api_key=key)
        model = genai.GenerativeModel(name, system_instruction=_SYSTEM_PROMPT)
        delay = wait
        for attempt in range(retries + 1):
            try:
                resp = model.generate_content(
                    prompt,
                    generation_config=genai.types.GenerationConfig(
                        temperature=0.1, max_output_tokens=1024,
                    ),
                )
                return resp.text.strip()
            except Exception as exc:
                last_err = exc
                msg = str(exc).lower()
                if "429" in msg or "quota" in msg:
                    if attempt < retries:
                        time.sleep(delay)
                        delay *= 2
                        continue
                    break
                raise RuntimeError(f"Gemini error ({name}): {exc}") from exc

    raise RuntimeError(
        f"All models rate-limited. Last error: {last_err}\n"
        "Wait a minute and try again."
    )


def _parse_json(raw):
    """Extract JSON dict from Gemini response."""
    raw = re.sub(r"^```(?:json)?\s*", "", raw)
    raw = re.sub(r"\s*```$", "", raw)
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        match = re.search(r"\{.*}", raw, re.DOTALL)
        if match:
            try:
                return json.loads(match.group())
            except json.JSONDecodeError:
                pass
    return None


def analyse_with_gemini(article_text, api_key=None, model_name=None):
    """Analyse an article and return a GeminiVerdict."""
    key = api_key or GEMINI_API_KEY
    if not key:
        raise ValueError("No Gemini API key configured. Set GEMINI_API_KEY in your .env file.")
    model_name = model_name or DEFAULT_MODEL

    if len(article_text) > MAX_ARTICLE_CHARS:
        article_text = article_text[:MAX_ARTICLE_CHARS] + "\n\n[Truncated]"

    prompt = f"Analyse this article — REAL or FAKE?\n\n---\n{article_text}\n---"
    models = [model_name] + [m for m in _FALLBACK_MODELS if m != model_name]
    raw = _call_with_retry(prompt, key, models)

    data = _parse_json(raw)
    if data is None:
        return GeminiVerdict("UNKNOWN", 0.5, f"Unparseable response: {raw[:300]}")

    label = data.get("label", "UNKNOWN").upper()
    if label not in ("FAKE", "REAL"):
        label = "UNKNOWN"

    return GeminiVerdict(
        label=label,
        confidence=min(max(float(data.get("confidence", 0.5)), 0.0), 1.0),
        reasoning=data.get("reasoning", "No reasoning provided."),
        red_flags=data.get("red_flags", []),
        credibility_indicators=data.get("credibility_indicators", []),
        suggestion=data.get("suggestion", ""),
    )


def is_gemini_available(api_key=None):
    key = api_key or GEMINI_API_KEY
    return bool(key and len(key) > 10 and key != "your_gemini_api_key_here")
