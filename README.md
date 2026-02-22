# Fake News Detector

A Streamlit web app that uses **Google Gemini AI** to assess the credibility of news articles.

## Features

- **Gemini-powered analysis** — credibility verdict, confidence score, reasoning, red flags, and credibility indicators
- **Model selector** — choose between Gemini 2.0 Flash, Flash-Lite, 2.5 Flash, and more from the sidebar
- **URL fetching** — paste a link and the app extracts article text automatically
- **Extractive summary** — highlights the most important sentences
- **Word cloud** — visual overview of key terms
- **Text statistics** — character, word, and sentence counts
- **Export to JSON** — download the full analysis result as a JSON file
- **History sidebar** — tracks recent analyses in the current session

## Project Structure

```
FakeNewsDetector/
├── app.py               # Streamlit dashboard
├── gemini_detector.py   # Gemini API integration with retry / fallback
├── preprocessing.py     # Text cleaning (stopwords, lemmatisation)
├── summarizer.py        # Extractive summariser
├── config.py            # Centralised settings (reads from .env)
├── .env                 # API key & overrides  ← keep this private!
├── .gitignore
├── requirements.txt
└── README.md
```

## Quick Start

```bash
cd FakeNewsDetector
python -m venv venv
venv\Scripts\activate        # Windows
pip install -r requirements.txt
```

### Set your API key

Copy `.env` and fill in your key (get one free at <https://aistudio.google.com/apikey>):

```
GEMINI_API_KEY=your_key_here
```

### Run the app

```bash
streamlit run app.py
```

Open **http://localhost:8501** in your browser.

## Configuration

All settings live in `config.py` and are overridable via `.env`:

| Variable | Default | Description |
|---|---|---|
| `GEMINI_API_KEY` | *(required)* | Your Google AI Studio key |
| `GEMINI_MODEL` | `gemini-2.0-flash` | Default model |

## Dependencies

streamlit, numpy, nltk, plotly, google-generativeai, python-dotenv, wordcloud, matplotlib, requests, beautifulsoup4

## License

MIT
