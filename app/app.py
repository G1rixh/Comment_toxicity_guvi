"""
Comment Toxicity Detection — Streamlit Application
Home page: project overview and business case map.
"""

import streamlit as st

from utils import LABELS, LABEL_DISPLAY, load_metrics, model_available, model_missing_warning

st.set_page_config(
    page_title='Comment Toxicity Detection',
    page_icon='🛡️',
    layout='wide',
    initial_sidebar_state='expanded',
)

# ----------------------------------------------------------------------- #
# Header                                                                  #
# ----------------------------------------------------------------------- #

st.title('🛡️ Deep Learning for Comment Toxicity Detection')
st.caption(
    'A multi-label NLP system to detect toxic, threatening, obscene, insulting, '
    'and identity-hate content in online comments — built for content moderation '
    'across 6 real-world business contexts.'
)

# ----------------------------------------------------------------------- #
# Model status banner                                                     #
# ----------------------------------------------------------------------- #

if not model_available():
    model_missing_warning()
    st.stop()

metrics = load_metrics()

col1, col2, col3, col4 = st.columns(4)
if metrics:
    col1.metric('Mean AUC', f"{metrics.get('mean_auc', 0):.4f}")
    col2.metric('Labels', len(LABELS))
    cfg = metrics.get('config', {})
    col3.metric('Train samples', f"{cfg.get('train_size', 0):,}")
    col4.metric('Vocab size', f"{cfg.get('max_features', 0):,}")
else:
    col1.metric('Model', 'Loaded')
    col2.metric('Labels', len(LABELS))
    col3.metric('Architecture', 'Bi-LSTM')
    col4.metric('Status', 'Ready')

st.divider()

# ----------------------------------------------------------------------- #
# Business case map                                                       #
# ----------------------------------------------------------------------- #

st.subheader('Business Use Cases')
st.markdown(
    'Each business case from the project brief is implemented as a dedicated '
    'page accessible from the sidebar. Click any card below or use the sidebar to navigate.'
)

USE_CASES = [
    {
        'icon': '💬', 'title': 'Social Media Platforms',
        'page': 'Single Comment Analyzer',
        'desc': 'Real-time, single-comment toxicity prediction with per-category scores '
                'and a suggested moderation action. Powers in-line flagging on platforms '
                'like Twitter/X, Reddit, Instagram comments.',
    },
    {
        'icon': '📊', 'title': 'Online Forums & Communities',
        'page': 'Bulk CSV Moderation',
        'desc': 'Upload a CSV of comments and get bulk predictions with filtering, '
                'sorting, and downloadable results. Use this to moderate user-generated '
                'content efficiently at scale.',
    },
    {
        'icon': '🛡️', 'title': 'Content Moderation Services',
        'page': 'Moderation Dashboard',
        'desc': 'Triage queue that splits a stream of comments into Auto-Approve, '
                'Flag-for-Review, and Auto-Remove buckets based on confidence tiers. '
                'Designed for moderation-as-a-service workflows.',
    },
    {
        'icon': '🎯', 'title': 'Brand Safety & Reputation',
        'page': 'Brand Safety Scorer',
        'desc': 'Aggregate brand safety score across a thread / article / channel. '
                'Brands and advertisers use this to decide whether their ads should '
                'appear alongside a given content surface.',
    },
    {
        'icon': '🎓', 'title': 'E-learning Platforms',
        'page': 'Education Mode',
        'desc': 'Stricter thresholds and hard-block on identity hate, designed for '
                'student-facing environments. Includes severity-aware feedback for '
                'educators.',
    },
    {
        'icon': '📰', 'title': 'News Websites & Media',
        'page': 'News Comment Moderator',
        'desc': 'Article-level moderation with auto-hide / escalate / approve workflows. '
                'Designed for newsroom comment sections where volume is high and '
                'reputational risk is significant.',
    },
]

cols = st.columns(2)
for i, uc in enumerate(USE_CASES):
    with cols[i % 2]:
        st.markdown(
            f"""
            <div style="
                background:#f8f9fa; padding:18px; border-radius:10px;
                border-left:4px solid #1976d2; margin-bottom:12px;
                min-height:170px;">
                <div style="font-size:20px; font-weight:600; margin-bottom:6px;">
                    {uc['icon']} {uc['title']}
                </div>
                <div style="font-size:13px; color:#555; margin-bottom:8px;">
                    📄 <b>Page:</b> {uc['page']}
                </div>
                <div style="font-size:14px; color:#333; line-height:1.5;">
                    {uc['desc']}
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

st.divider()

# ----------------------------------------------------------------------- #
# Architecture / methodology                                              #
# ----------------------------------------------------------------------- #

with st.expander('🔬 How the model works', expanded=False):
    st.markdown(
        """
        **Dataset:** Jigsaw Toxic Comment Classification Challenge (~159k Wikipedia comments).

        **Task:** Multi-label classification across 6 toxicity categories.
        A single comment can belong to multiple categories (e.g. both `toxic` and `insult`),
        so we use sigmoid activation with binary cross-entropy loss — **not** softmax.

        **Architecture:**

        ```
        Embedding(20k → 128)
            ↓
        SpatialDropout1D(0.2)
            ↓
        Bidirectional LSTM(64, return_sequences=True)
            ↓
        GlobalMaxPool1D
            ↓
        Dense(64, relu) + Dropout(0.3)
            ↓
        Dense(6, sigmoid)
        ```

        **Preprocessing pipeline** (identical at train and inference time):
        lowercase → strip URLs → remove non-alpha → drop stopwords (keeping negations
        like *not*, *never* which matter for toxicity) → tokenize → pad to 150 tokens.

        **Decision tiers** used across all business case pages:
        - `score < 0.30` → **Safe** → auto-approve
        - `0.30 ≤ score < 0.70` → **Review** → flag for human moderator
        - `score ≥ 0.70` → **Toxic** → auto-remove

        Where *score* = max probability across the 6 labels.
        """
    )

with st.expander('📊 Toxicity categories explained', expanded=False):
    st.markdown(
        """
        | Label | Meaning |
        |---|---|
        | **Toxic** | General rude, disrespectful, or unreasonable language likely to make someone leave a discussion |
        | **Severe Toxic** | Extreme version of toxic — direct attacks and hostility |
        | **Obscene** | Profanity, vulgar language |
        | **Threat** | Statements that threaten violence or harm |
        | **Insult** | Personal attacks, name-calling |
        | **Identity Hate** | Attacks based on race, religion, gender, sexual orientation, nationality, etc. |
        """
    )

# ----------------------------------------------------------------------- #
# Sidebar instructions                                                    #
# ----------------------------------------------------------------------- #

st.sidebar.success('👉 Choose a business case from the menu above')
st.sidebar.markdown('---')
st.sidebar.markdown(
    """
    **Quick start**

    1. **Single Comment Analyzer** — paste any comment, see live toxicity scores
    2. **Bulk CSV Moderation** — upload `assets/sample_comments.csv` to test
    3. **Model Insights** — view training curves and per-label AUC

    **Built with:** TensorFlow · Keras · Streamlit · NLTK
    """
)
