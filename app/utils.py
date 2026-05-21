"""
Shared utilities for the Comment Toxicity Detection Streamlit app.

Centralises model loading, text preprocessing, and prediction so every page
uses the exact same pipeline as the training notebook.
"""

from __future__ import annotations

import json
import os
import pickle
import re
from pathlib import Path
from typing import Dict, List

import nltk
import numpy as np
import pandas as pd
import streamlit as st

# Defer heavy TF import until needed (faster Streamlit cold start)
# but expose via lazy loader.

LABELS: List[str] = ['toxic', 'severe_toxic', 'obscene', 'threat', 'insult', 'identity_hate']

LABEL_DISPLAY: Dict[str, str] = {
    'toxic': 'Toxic',
    'severe_toxic': 'Severe Toxic',
    'obscene': 'Obscene',
    'threat': 'Threat',
    'insult': 'Insult',
    'identity_hate': 'Identity Hate',
}

# Threshold tiers used across multiple pages
SAFE_THRESHOLD = 0.30          # below this = safe
REVIEW_THRESHOLD = 0.50        # 0.30 - 0.50 = needs human review
TOXIC_THRESHOLD = 0.70         # above 0.70 = high-confidence toxic

# Paths (resolved relative to repo root)
PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = PROJECT_ROOT / 'models'
MODEL_PATH = MODELS_DIR / 'toxicity_model.keras'
TOKENIZER_PATH = MODELS_DIR / 'tokenizer.pkl'
METRICS_PATH = MODELS_DIR / 'model_metrics.json'

MAX_LEN = 150


# --------------------------------------------------------------------------- #
# Text Preprocessing                                                          #
# --------------------------------------------------------------------------- #

def _get_stopwords() -> set:
    """Lazy-load NLTK stopwords (download on first call)."""
    try:
        from nltk.corpus import stopwords
        sw = set(stopwords.words('english'))
    except LookupError:
        nltk.download('stopwords', quiet=True)
        from nltk.corpus import stopwords
        sw = set(stopwords.words('english'))
    # Keep negations - they matter for toxicity
    sw -= {'no', 'not', 'nor', 'never', 'none', 'nothing'}
    return sw


_STOP_WORDS_CACHE: set | None = None


def clean_text(text: str) -> str:
    """Identical cleaning function to the training notebook.

    Lowercases, strips URLs, removes non-alpha chars, drops stopwords
    (preserving negation words).
    """
    global _STOP_WORDS_CACHE
    if _STOP_WORDS_CACHE is None:
        _STOP_WORDS_CACHE = _get_stopwords()

    text = str(text).lower()
    text = re.sub(r'http\S+|www\.\S+', ' ', text)
    text = re.sub(r'\s+', ' ', text)
    text = re.sub(r"[^a-z\s']", ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    tokens = [t for t in text.split() if t not in _STOP_WORDS_CACHE and len(t) > 1]
    return ' '.join(tokens)


# --------------------------------------------------------------------------- #
# Model loading (cached)                                                      #
# --------------------------------------------------------------------------- #

@st.cache_resource(show_spinner='Loading toxicity model...')
def load_model_and_tokenizer():
    """Load Keras model + tokenizer. Cached so each Streamlit session loads once."""
    if not MODEL_PATH.exists() or not TOKENIZER_PATH.exists():
        return None, None

    # Import TF here to keep cold start fast
    from tensorflow.keras.models import load_model
    model = load_model(MODEL_PATH, compile=False)
    with open(TOKENIZER_PATH, 'rb') as f:
        tokenizer = pickle.load(f)
    return model, tokenizer


@st.cache_data(show_spinner=False)
def load_metrics() -> dict:
    """Load training metrics JSON, return {} if missing."""
    if not METRICS_PATH.exists():
        return {}
    with open(METRICS_PATH, 'r') as f:
        return json.load(f)


def model_available() -> bool:
    return MODEL_PATH.exists() and TOKENIZER_PATH.exists()


# --------------------------------------------------------------------------- #
# Prediction                                                                  #
# --------------------------------------------------------------------------- #

def predict_batch(texts: List[str]) -> np.ndarray:
    """Predict toxicity probabilities for a list of texts.

    Returns array of shape (n_texts, 6) with one probability per label.
    """
    model, tokenizer = load_model_and_tokenizer()
    if model is None:
        raise RuntimeError(
            'Model artifacts not found. Please train the model in Colab '
            'and place toxicity_model.keras + tokenizer.pkl in the models/ directory.'
        )
    from tensorflow.keras.preprocessing.sequence import pad_sequences

    cleaned = [clean_text(t) for t in texts]
    seq = tokenizer.texts_to_sequences(cleaned)
    padded = pad_sequences(seq, maxlen=MAX_LEN, padding='post', truncating='post')
    preds = model.predict(padded, batch_size=64, verbose=0)
    return preds


def predict_one(text: str) -> Dict[str, float]:
    """Predict toxicity for a single comment, return dict of label -> probability."""
    preds = predict_batch([text])[0]
    return dict(zip(LABELS, preds.tolist()))


# --------------------------------------------------------------------------- #
# Decision logic                                                              #
# --------------------------------------------------------------------------- #

def overall_toxicity_score(pred: Dict[str, float]) -> float:
    """Single 0-1 toxicity score = max across all labels.

    Using max (rather than mean) because a comment with even ONE high-confidence
    toxic category should be treated as toxic.
    """
    return float(max(pred.values()))


def get_verdict(pred: Dict[str, float]) -> str:
    """Categorical verdict: 'safe' | 'review' | 'toxic'."""
    score = overall_toxicity_score(pred)
    if score < SAFE_THRESHOLD:
        return 'safe'
    if score < TOXIC_THRESHOLD:
        return 'review'
    return 'toxic'


def get_moderation_action(pred: Dict[str, float]) -> str:
    """Suggested action: 'auto_approve' | 'flag_for_review' | 'auto_remove'."""
    verdict = get_verdict(pred)
    return {
        'safe': 'auto_approve',
        'review': 'flag_for_review',
        'toxic': 'auto_remove',
    }[verdict]


def get_triggered_labels(pred: Dict[str, float], threshold: float = REVIEW_THRESHOLD) -> List[str]:
    """Return list of labels that exceed the threshold."""
    return [label for label, prob in pred.items() if prob >= threshold]


# --------------------------------------------------------------------------- #
# Streamlit UI helpers                                                        #
# --------------------------------------------------------------------------- #

VERDICT_STYLES = {
    'safe':   {'color': '#2e7d32', 'bg': '#e8f5e9', 'icon': '✅', 'label': 'SAFE'},
    'review': {'color': '#ef6c00', 'bg': '#fff3e0', 'icon': '⚠️', 'label': 'NEEDS REVIEW'},
    'toxic':  {'color': '#c62828', 'bg': '#ffebee', 'icon': '🚫', 'label': 'TOXIC'},
}


def render_verdict_badge(verdict: str, score: float):
    """Render a colored verdict badge."""
    s = VERDICT_STYLES[verdict]
    st.markdown(
        f"""
        <div style="
            background:{s['bg']}; color:{s['color']};
            padding:14px 20px; border-radius:10px;
            border-left:5px solid {s['color']};
            font-size:18px; font-weight:600;
            margin: 8px 0;">
            {s['icon']} {s['label']} &nbsp;·&nbsp; Toxicity score: {score:.3f}
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_label_bars(pred: Dict[str, float], threshold: float = 0.5):
    """Render per-label probability bars."""
    for label, prob in sorted(pred.items(), key=lambda x: -x[1]):
        color = '#c62828' if prob >= threshold else '#90caf9'
        pct = int(prob * 100)
        st.markdown(
            f"""
            <div style="margin: 6px 0;">
                <div style="display:flex; justify-content:space-between; font-size:13px;">
                    <span><b>{LABEL_DISPLAY[label]}</b></span>
                    <span>{prob:.3f}</span>
                </div>
                <div style="background:#eee; border-radius:6px; height:18px; overflow:hidden;">
                    <div style="background:{color}; width:{pct}%; height:100%;"></div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )


def model_missing_warning():
    """Standard warning displayed on every page when model is not loaded."""
    st.error('⚠️ Model artifacts not found.')
    st.markdown(
        f"""
        Run the training notebook in Google Colab, then place these files in `models/`:

        - `toxicity_model.keras`
        - `tokenizer.pkl`
        - `model_metrics.json`

        Expected at: `{MODELS_DIR}`
        """
    )


# --------------------------------------------------------------------------- #
# Bulk helpers                                                                #
# --------------------------------------------------------------------------- #

def build_predictions_df(texts: List[str]) -> pd.DataFrame:
    """Build a DataFrame with original text, per-label scores, verdict, action."""
    preds = predict_batch(texts)
    df = pd.DataFrame(preds, columns=LABELS)
    df.insert(0, 'comment', texts)
    df['toxicity_score'] = df[LABELS].max(axis=1)
    df['verdict'] = df['toxicity_score'].apply(
        lambda s: 'safe' if s < SAFE_THRESHOLD
                  else 'review' if s < TOXIC_THRESHOLD
                  else 'toxic'
    )
    df['suggested_action'] = df['verdict'].map({
        'safe': 'auto_approve',
        'review': 'flag_for_review',
        'toxic': 'auto_remove',
    })
    return df
