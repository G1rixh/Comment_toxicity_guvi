"""
Business Case 1 — Social Media Platforms
Real-time single-comment toxicity prediction with verdict and moderation action.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import streamlit as st

from utils import (
    LABELS, LABEL_DISPLAY,
    SAFE_THRESHOLD, REVIEW_THRESHOLD, TOXIC_THRESHOLD,
    get_triggered_labels, get_verdict, get_moderation_action,
    model_available, model_missing_warning,
    overall_toxicity_score, predict_one,
    render_label_bars, render_verdict_badge,
)

st.set_page_config(page_title='Single Comment Analyzer', page_icon='💬', layout='wide')

st.title('💬 Single Comment Analyzer')
st.caption('Business Case 1: Social Media Platforms — real-time toxicity detection')
st.markdown(
    '> *Platforms like Twitter/X, Reddit, and Instagram can call this on every '
    'incoming comment to flag toxicity before it reaches other users.*'
)

if not model_available():
    model_missing_warning()
    st.stop()

# --------------------------------------------------------------------- #
# Input                                                                 #
# --------------------------------------------------------------------- #

EXAMPLES = {
    '— pick an example —': '',
    'Friendly comment': 'Thanks for sharing this, I learned a lot from your post!',
    'Mildly negative': "I don't really agree with you, but I respect your view.",
    'Insulting': "You are such an idiot, I can't believe anyone takes you seriously.",
    'Threatening': "If I ever see you in person I'll make you regret what you said.",
    'Identity attack': "People like you don't belong here, go back to where you came from.",
    'Profane': "This is total garbage, what a stupid f***ing waste of time.",
}

col_input, col_examples = st.columns([3, 1])

with col_examples:
    st.markdown('**Try an example:**')
    example_choice = st.selectbox('examples', list(EXAMPLES.keys()), label_visibility='collapsed')

with col_input:
    default_text = EXAMPLES[example_choice]
    comment = st.text_area(
        'Enter a comment to analyze',
        value=default_text,
        height=140,
        placeholder='Paste a comment here...',
        key=f'comment_input_{example_choice}',
    )

analyze = st.button('🔍 Analyze', type='primary', use_container_width=False)

# --------------------------------------------------------------------- #
# Output                                                                #
# --------------------------------------------------------------------- #

if analyze and comment.strip():
    with st.spinner('Analyzing...'):
        pred = predict_one(comment)
        score = overall_toxicity_score(pred)
        verdict = get_verdict(pred)
        action = get_moderation_action(pred)
        triggered = get_triggered_labels(pred, threshold=REVIEW_THRESHOLD)

    st.markdown('### Result')
    render_verdict_badge(verdict, score)

    col_left, col_right = st.columns([3, 2])

    with col_left:
        st.markdown('#### Per-category breakdown')
        render_label_bars(pred, threshold=REVIEW_THRESHOLD)

    with col_right:
        st.markdown('#### Suggested platform action')

        action_styles = {
            'auto_approve': ('✅', '#2e7d32', 'Auto-approve', 'Publish the comment normally.'),
            'flag_for_review': ('⚠️', '#ef6c00', 'Flag for human moderator',
                                'Send to the moderation queue for human judgment.'),
            'auto_remove': ('🚫', '#c62828', 'Auto-remove + notify',
                            'Hide the comment and notify the user that it violated community guidelines.'),
        }
        icon, color, title, desc = action_styles[action]
        st.markdown(
            f"""
            <div style="background:#f5f5f5; padding:16px; border-radius:10px;
                        border-left:5px solid {color};">
                <div style="font-size:18px; font-weight:600; color:{color};">
                    {icon} {title}
                </div>
                <div style="font-size:13px; color:#555; margin-top:6px;">{desc}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        if triggered:
            st.markdown('**Triggered categories** (score ≥ 0.50):')
            for label in triggered:
                st.markdown(f'- {LABEL_DISPLAY[label]} ({pred[label]:.3f})')
        else:
            st.markdown('*No categories above review threshold.*')

    with st.expander('Raw model output (JSON)'):
        st.json({k: round(v, 4) for k, v in pred.items()})

elif analyze:
    st.warning('Please enter a comment to analyze.')

# --------------------------------------------------------------------- #
# Threshold reference                                                   #
# --------------------------------------------------------------------- #

with st.sidebar:
    st.markdown('### Decision thresholds')
    st.markdown(
        f"""
        - `< {SAFE_THRESHOLD}` → Safe (auto-approve)
        - `{SAFE_THRESHOLD} – {TOXIC_THRESHOLD}` → Review
        - `≥ {TOXIC_THRESHOLD}` → Toxic (auto-remove)

        Score = max probability across the 6 toxicity categories.
        """
    )
