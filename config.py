"""Centralised configuration for the Fake News Detector."""

from __future__ import annotations

import os
from pathlib import Path

# Load .env automatically when the module is imported
try:
    from dotenv import load_dotenv
    load_dotenv(Path(__file__).parent / ".env")
except ImportError:
    pass  # python-dotenv not installed; fall back to real env vars

# ── Gemini ────────────────────────────────────────────────────────────────────
GEMINI_API_KEY: str = os.getenv("GEMINI_API_KEY", "")

AVAILABLE_MODELS: list[str] = [
    "gemini-2.0-flash",
    "gemini-2.0-flash-lite",
    "gemini-2.5-flash",
    "gemini-2.5-flash-lite",
]

DEFAULT_MODEL: str = os.getenv("GEMINI_MODEL", AVAILABLE_MODELS[0])

# ── Analysis ──────────────────────────────────────────────────────────────────
MAX_ARTICLE_CHARS: int = 15_000   # truncate longer articles before sending
DEFAULT_SUMMARY_SENTENCES: int = 3

# ── UI ────────────────────────────────────────────────────────────────────────
APP_TITLE: str  = "Fake News Detector"
APP_ICON: str   = "🔍"
HISTORY_LIMIT: int = 8
