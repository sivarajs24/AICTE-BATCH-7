"""Extractive text summarisation for the Fake News Detector."""

import math
import re
from collections import Counter

import nltk

try:
    nltk.data.find("tokenizers/punkt_tab")
except LookupError:
    nltk.download("punkt_tab", quiet=True)

from nltk.tokenize import sent_tokenize


def _score_sentences(sentences):
    """Score each sentence by normalised term frequency."""
    freq = Counter()
    for s in sentences:
        freq.update(re.findall(r"[a-z]+", s.lower()))

    if not freq:
        return [0.0] * len(sentences)

    peak = max(freq.values())
    for w in freq:
        freq[w] /= peak

    scores = []
    for s in sentences:
        words = re.findall(r"[a-z]+", s.lower())
        total = sum(freq.get(w, 0) for w in words)
        scores.append(total / (math.log2(len(words) + 1) + 1) if words else 0.0)
    return scores


def extractive_summary(text, num_sentences=3):
    """Return the top N most important sentences."""
    sentences = sent_tokenize(text)
    if len(sentences) <= num_sentences:
        return text

    scores = _score_sentences(sentences)
    ranked = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
    top = sorted(ranked[:num_sentences])
    return " ".join(sentences[i] for i in top)


def summarize(text, method="extractive", **kwargs):
    """Convenience wrapper — currently only extractive is supported."""
    if not text or not text.strip():
        return ""
    return extractive_summary(text, **kwargs)
