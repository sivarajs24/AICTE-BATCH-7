"""Text cleaning utilities for the Fake News Detector."""

import re
import string
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

for res in ("stopwords", "wordnet", "omw-1.4", "punkt_tab"):
    path = f"corpora/{res}" if res != "punkt_tab" else f"tokenizers/{res}"
    try:
        nltk.data.find(path)
    except LookupError:
        nltk.download(res, quiet=True)

_lemmatizer = WordNetLemmatizer()
_stop_words = set(stopwords.words("english"))


def clean_text(text):
    """Clean raw text: lowercase, strip URLs/HTML, remove punctuation, lemmatise."""
    if not isinstance(text, str):
        return ""

    text = text.lower()
    text = re.sub(r"https?://\S+|www\.\S+", "", text)
    text = re.sub(r"<.*?>", "", text)
    text = re.sub(f"[{re.escape(string.punctuation)}]", " ", text)
    text = re.sub(r"\d+", " ", text)

    tokens = [
        _lemmatizer.lemmatize(w)
        for w in text.split()
        if w not in _stop_words and len(w) > 2
    ]
    return " ".join(tokens)
