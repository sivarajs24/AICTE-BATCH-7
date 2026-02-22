import json
import sys
from datetime import datetime
from pathlib import Path

import streamlit as st
import numpy as np
import plotly.graph_objects as go

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import AVAILABLE_MODELS, DEFAULT_MODEL, APP_TITLE, APP_ICON, HISTORY_LIMIT, DEFAULT_SUMMARY_SENTENCES
from preprocessing import clean_text
from summarizer import summarize
from gemini_detector import analyse_with_gemini, is_gemini_available, GeminiVerdict

# --- Page setup ---

st.set_page_config(
    page_title=APP_TITLE,
    page_icon=APP_ICON,
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
    /* Force light theme */
    body, .stApp { background-color: #ffffff !important; color: #1a1a1a !important; }
    section[data-testid="stSidebar"] { background-color: #f7f7f8 !important; }
    section[data-testid="stSidebar"] * { color: #1a1a1a !important; }

    /* All text dark */
    .stMarkdown, .stMarkdown p, .stMarkdown li,
    .stMarkdown h1, .stMarkdown h2, .stMarkdown h3, .stMarkdown h4,
    label, .stTextInput label, .stTextArea label,
    .stSlider label, .stCheckbox label,
    [data-testid="stMetricValue"], [data-testid="stMetricLabel"],
    .stTabs [data-baseweb="tab"],
    .stCaption, span, p { color: #1a1a1a !important; }

    /* Tab styling */
    .stTabs [data-baseweb="tab-list"] { gap: 8px; }
    .stTabs [data-baseweb="tab"] { background: #f0f0f0 !important; border-radius: 6px; color: #1a1a1a !important; }
    .stTabs [aria-selected="true"] { background: #e0e7ff !important; font-weight: 600; }

    /* Input fields */
    .stTextArea textarea, .stTextInput input { background: #ffffff !important; color: #1a1a1a !important; border: 1px solid #d0d0d0 !important; font-size: 0.95rem; }

    /* Buttons */
    .stButton > button[kind="primary"] { background: #4285f4 !important; color: #fff !important; }

    /* Custom cards */
    .header { font-size: 2rem; font-weight: 700; color: #111 !important; text-align: center; margin-top: 0.5rem; }
    .tagline { text-align: center; color: #666 !important; font-size: 0.95rem; margin-bottom: 1.8rem; }

    .verdict-card { padding: 1.8rem 1rem; border-radius: 14px; text-align: center; margin: 0.4rem 0; }
    .verdict-real { background: #e8f5e9 !important; border: 1.5px solid #34a853; }
    .verdict-fake { background: #fce4ec !important; border: 1.5px solid #ea4335; }
    .verdict-unknown { background: #fff8e1 !important; border: 1.5px solid #f59e0b; }
    .verdict-label { font-size: 2.6rem; font-weight: 800; margin: 0; color: #111 !important; }
    .verdict-conf { font-size: 1rem; color: #444 !important; margin-top: 0.3rem; }

    .reason-box { padding: 1rem 1.2rem; border-radius: 8px; background: #f5f5f5 !important; border-left: 3px solid #4285f4; margin: 0.6rem 0; line-height: 1.6; color: #222 !important; }
    .flag-red { color: #d32f2f !important; margin: 2px 0; }
    .flag-green { color: #2e7d32 !important; margin: 2px 0; }

    /* Metric cards */
    [data-testid="stMetricValue"] { color: #1a1a1a !important; }
    [data-testid="stMetricLabel"] { color: #555 !important; }

    hr { border: none; border-top: 1px solid #e0e0e0; }
</style>
""", unsafe_allow_html=True)


# --- Helpers ---

def gauge_chart(score, title="Credibility Score"):
    color = "#34a853" if score >= 70 else "#f59e0b" if score >= 40 else "#ea4335"
    fig = go.Figure(go.Indicator(
        mode="gauge+number", value=score,
        number={"suffix": "%", "font": {"size": 40, "color": "#222"}},
        title={"text": title, "font": {"size": 16, "color": "#555"}},
        gauge={
            "axis": {"range": [0, 100], "tickwidth": 1, "tickcolor": "#ddd"},
            "bar": {"color": color, "thickness": 0.25},
            "bgcolor": "#fafafa",
            "steps": [
                {"range": [0, 40], "color": "#fef2f2"},
                {"range": [40, 70], "color": "#fffbeb"},
                {"range": [70, 100], "color": "#f0faf2"},
            ],
        },
    ))
    fig.update_layout(
        height=260, margin=dict(t=50, b=10, l=25, r=25),
        paper_bgcolor="white", plot_bgcolor="white",
    )
    return fig


def fetch_article(url):
    try:
        import requests
        from bs4 import BeautifulSoup
        resp = requests.get(url, headers={"User-Agent": "Mozilla/5.0"}, timeout=10)
        resp.raise_for_status()
        soup = BeautifulSoup(resp.text, "html.parser")
        for tag in soup(["script", "style", "nav", "footer", "header"]):
            tag.decompose()
        text = " ".join(p.get_text(strip=True) for p in soup.find_all("p"))
        return text if len(text) > 100 else None
    except Exception:
        return None


def wordcloud_figure(text):
    try:
        from wordcloud import WordCloud
        import matplotlib.pyplot as plt
        wc = WordCloud(
            width=700, height=320, background_color="white",
            colormap="Blues", max_words=60,
        ).generate(text)
        fig, ax = plt.subplots(figsize=(8, 3.5))
        ax.imshow(wc, interpolation="bilinear")
        ax.axis("off")
        plt.tight_layout(pad=0)
        return fig
    except ImportError:
        return None


def show_verdict(verdict: GeminiVerdict):
    if verdict.label == "REAL":
        css, icon = "verdict-real", "✅"
    elif verdict.label == "FAKE":
        css, icon = "verdict-fake", "❌"
    else:
        css, icon = "verdict-unknown", "⚠️"

    left, right = st.columns(2)

    with left:
        st.markdown(
            f'<div class="verdict-card {css}">'
            f'<p class="verdict-label">{icon} {verdict.label}</p>'
            f'<p class="verdict-conf">Confidence: {verdict.confidence:.0%}</p>'
            f'</div>', unsafe_allow_html=True,
        )

    with right:
        real_pct = verdict.confidence * 100 if verdict.label == "REAL" else (1 - verdict.confidence) * 100
        st.plotly_chart(gauge_chart(real_pct), use_container_width=True)

    st.markdown("**AI Reasoning**")
    st.markdown(f'<div class="reason-box">{verdict.reasoning}</div>', unsafe_allow_html=True)

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Red Flags**")
        if verdict.red_flags:
            for f in verdict.red_flags:
                st.markdown(f'<p class="flag-red">⚠ {f}</p>', unsafe_allow_html=True)
        else:
            st.caption("None detected")
    with c2:
        st.markdown("**Credibility Signals**")
        if verdict.credibility_indicators:
            for c in verdict.credibility_indicators:
                st.markdown(f'<p class="flag-green">✓ {c}</p>', unsafe_allow_html=True)
        else:
            st.caption("None found")

    if verdict.suggestion:
        st.info(f"💡 {verdict.suggestion}")


# --- Session ---

if "history" not in st.session_state:
    st.session_state.history = []

# --- Sidebar ---

with st.sidebar:
    st.markdown("### Settings")
    selected_model = st.selectbox(
        "Gemini model",
        AVAILABLE_MODELS,
        index=AVAILABLE_MODELS.index(DEFAULT_MODEL) if DEFAULT_MODEL in AVAILABLE_MODELS else 0,
    )
    summary_len = st.slider("Summary length", 1, 5, DEFAULT_SUMMARY_SENTENCES)
    show_wc = st.checkbox("Word cloud", value=True)

    st.markdown("---")
    st.markdown("### History")
    if st.session_state.history:
        for entry in reversed(st.session_state.history[-HISTORY_LIMIT:]):
            icon = "✅" if entry["label"] == "REAL" else "❌"
            st.caption(f"{icon} **{entry['label']}** {entry['confidence']:.0%} — {entry['time']}")
        if st.button("Clear"):
            st.session_state.history = []
            st.rerun()
    else:
        st.caption("No analyses yet")

    st.markdown("---")
    gemini_ok = is_gemini_available()
    st.caption("🟢 Gemini connected" if gemini_ok else "🔴 Gemini not configured")

# --- Main ---

st.markdown('<p class="header">🔍 Fake News Detector</p>', unsafe_allow_html=True)
st.markdown('<p class="tagline">Paste an article or URL to verify its credibility with Gemini AI</p>', unsafe_allow_html=True)

if not gemini_ok:
    st.error("Gemini API key missing. Add it in `gemini_detector.py`.")
    st.stop()

tab_text, tab_url = st.tabs(["Paste Text", "Enter URL"])
article = ""

with tab_text:
    typed = st.text_area("Article text", height=200, placeholder="Paste the news article here…")
    if typed:
        article = typed

with tab_url:
    url = st.text_input("URL", placeholder="https://example.com/article")
    if url:
        with st.spinner("Fetching…"):
            fetched = fetch_article(url)
        if fetched:
            article = fetched
            st.success(f"Fetched {len(fetched):,} characters")
        else:
            st.warning("Couldn't extract text from that URL.")

run = st.button("Analyse", type="primary", disabled=not article.strip(), use_container_width=False)

if run and article.strip():
    st.markdown("---")

    verdict = None
    with st.spinner("Analysing…"):
        try:
            verdict = analyse_with_gemini(article, model_name=selected_model)
            show_verdict(verdict)
            st.session_state.history.append({
                "text": article[:200],
                "label": verdict.label,
                "confidence": verdict.confidence,
                "time": datetime.now().strftime("%H:%M"),
            })
        except (ValueError, RuntimeError) as e:
            st.error(str(e))

    st.markdown("---")
    t1, t2, t3, t4 = st.tabs(["Summary", "Word Cloud", "Stats", "Export"])

    with t1:
        st.write(summarize(article, method="extractive", num_sentences=summary_len))

    with t2:
        if show_wc:
            fig = wordcloud_figure(clean_text(article))
            if fig:
                st.pyplot(fig)
            else:
                st.caption("Install `wordcloud` package to enable this.")

    with t3:
        words = article.split()
        sents = article.count(".") + article.count("!") + article.count("?")
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Chars", f"{len(article):,}")
        c2.metric("Words", f"{len(words):,}")
        c3.metric("Sentences", max(sents, 1))
        c4.metric("Avg word", f"{np.mean([len(w) for w in words]):.1f}")

    with t4:
        if verdict is not None:
            export_data = {
                "analysed_at": datetime.now().isoformat(),
                "model": selected_model,
                "verdict": verdict.label,
                "confidence": round(verdict.confidence, 4),
                "reasoning": verdict.reasoning,
                "red_flags": verdict.red_flags,
                "credibility_indicators": verdict.credibility_indicators,
                "suggestion": verdict.suggestion,
                "article_preview": article[:500],
            }
            st.download_button(
                label="⬇ Download result as JSON",
                data=json.dumps(export_data, indent=2, ensure_ascii=False),
                file_name=f"verdict_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json",
                mime="application/json",
            )
        else:
            st.caption("No result to export — analysis did not complete.")
