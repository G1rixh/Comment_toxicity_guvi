"""
Business Case 5 — E-learning Platforms and Educational Websites
Stricter thresholds + hard-block on identity hate for student-facing environments.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd
import streamlit as st

from utils import (
    LABELS, LABEL_DISPLAY,
    model_available, model_missing_warning,
    predict_one, overall_toxicity_score,
    render_label_bars,
)

st.set_page_config(page_title='Education Mode', page_icon='🎓', layout='wide')

st.title('🎓 Education Mode')
st.caption('Business Case 5: E-learning Platforms and Educational Websites')
st.markdown(
    '> *E-learning platforms (Coursera-style forums, school LMS chat, K-12 discussion '
    'boards) need stricter rules than general social media. This mode lowers thresholds, '
    'hard-blocks identity hate, and provides educator-friendly feedback.*'
)

if not model_available():
    model_missing_warning()
    st.stop()

# --------------------------------------------------------------------- #
# Configuration                                                         #
# --------------------------------------------------------------------- #

with st.sidebar:
    st.markdown('### Audience profile')
    audience = st.radio(
        'Learner age group',
        ['Adult learners (18+)', 'High school (14-18)', 'Middle school (11-13)', 'Elementary (under 11)'],
    )

# Lower thresholds = stricter. Identity hate ALWAYS blocks regardless of age.
AUDIENCE_CONFIG = {
    'Adult learners (18+)':     {'safe': 0.30, 'review': 0.50, 'block': 0.70, 'obscene_block': 0.60},
    'High school (14-18)':      {'safe': 0.20, 'review': 0.35, 'block': 0.55, 'obscene_block': 0.40},
    'Middle school (11-13)':    {'safe': 0.15, 'review': 0.25, 'block': 0.40, 'obscene_block': 0.25},
    'Elementary (under 11)':    {'safe': 0.10, 'review': 0.20, 'block': 0.30, 'obscene_block': 0.15},
}
cfg = AUDIENCE_CONFIG[audience]

st.info(
    f'**Active profile:** {audience} · '
    f'Thresholds — safe < {cfg["safe"]} · review < {cfg["review"]} · block ≥ {cfg["block"]} · '
    f'obscene hard-block ≥ {cfg["obscene_block"]} · identity-hate always blocks.'
)

# --------------------------------------------------------------------- #
# Input                                                                 #
# --------------------------------------------------------------------- #

EXAMPLES = {
    'Pick example...': '',
    'Asking a doubt': 'Sir I did not understand the second step, can you explain again?',
    'Disagreement (polite)': "I don't think that's quite right — the answer should be 4, not 5.",
    'Disagreement (rough)': "That's a stupid answer, anyone can see it's wrong.",
    'Personal attack': 'You are the worst teacher I have ever had and nobody likes you.',
    'Obscene slang': 'This homework is f***ing pointless garbage.',
    'Identity-based insult': 'Girls are too dumb to understand math anyway.',
}

st.markdown('### Submit a comment for review')

example_choice = st.selectbox('Try an example:', list(EXAMPLES.keys()))
default_text = EXAMPLES[example_choice]

comment = st.text_area(
    'Comment',
    value=default_text,
    height=120,
    key=f'edu_input_{example_choice}',
)

if st.button('Check', type='primary') and comment.strip():

    pred = predict_one(comment)
    score = overall_toxicity_score(pred)

    # Decision logic with audience-aware rules
    hard_blocks = []
    if pred['identity_hate'] >= 0.5:
        hard_blocks.append('identity_hate')
    if pred['threat'] >= 0.5:
        hard_blocks.append('threat')
    if pred['obscene'] >= cfg['obscene_block']:
        hard_blocks.append('obscene')

    if hard_blocks:
        verdict, color, icon, action = 'BLOCKED', '#c62828', '🚫', 'block'
        reasons = [f"{LABEL_DISPLAY[l]} ({pred[l]:.2f})" for l in hard_blocks]
        explainer = (
            f'Hard block triggered for: **{", ".join(reasons)}**. '
            f'Identity-based attacks and threats are never allowed in learning spaces; '
            f'obscenity over {cfg["obscene_block"]} is blocked for this age group.'
        )
    elif score >= cfg['block']:
        verdict, color, icon, action = 'BLOCKED', '#c62828', '🚫', 'block'
        explainer = (
            f'Overall toxicity score {score:.2f} ≥ block threshold {cfg["block"]} '
            f'for this age group.'
        )
    elif score >= cfg['review']:
        verdict, color, icon, action = 'NEEDS EDUCATOR REVIEW', '#ef6c00', '⚠️', 'review'
        explainer = (
            f'Overall toxicity score {score:.2f} is in the review band '
            f'({cfg["review"]} – {cfg["block"]}). Routed to the educator for context-aware judgment.'
        )
    elif score >= cfg['safe']:
        verdict, color, icon, action = 'MILD - ALLOW WITH FEEDBACK', '#1976d2', 'ℹ️', 'soft_feedback'
        explainer = (
            f'Overall toxicity score {score:.2f} is mild but above the safe threshold '
            f'({cfg["safe"]}) for this age group. Show the student a gentle nudge: '
            f'"Try rephrasing more respectfully."'
        )
    else:
        verdict, color, icon, action = 'OK', '#2e7d32', '✅', 'allow'
        explainer = f'Score {score:.2f} is below the safe threshold ({cfg["safe"]}).'

    # --------------------------------------------------------------- #
    # Render verdict                                                  #
    # --------------------------------------------------------------- #

    st.markdown('### Result')
    st.markdown(
        f"""
        <div style="background:#f8f9fa; padding:18px; border-radius:10px;
                    border-left:5px solid {color};">
            <div style="font-size:22px; font-weight:700; color:{color};">
                {icon} {verdict}
            </div>
            <div style="font-size:14px; color:#333; margin-top:8px; line-height:1.5;">
                {explainer}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    col1, col2 = st.columns([3, 2])

    with col1:
        st.markdown('#### Category scores')
        render_label_bars(pred, threshold=cfg['review'])

    with col2:
        st.markdown('#### Educator note')
        notes = {
            'block': (
                'This comment was hidden from the discussion thread. The student '
                'received a notification with the community guidelines. Their account '
                'has a warning flag for educator review.'
            ),
            'review': (
                'Held for educator review. The comment is **not** visible to other students '
                'until you approve, edit, or reject it. Context (sarcasm, debate, technical '
                'argument) may make it acceptable.'
            ),
            'soft_feedback': (
                'Comment is published. The student sees a small in-line prompt suggesting '
                'a more respectful phrasing, but is not penalized.'
            ),
            'allow': (
                'Published normally. No moderation action needed.'
            ),
        }
        st.markdown(notes[action])

        # Suggested student-facing message
        if action in ('block', 'review'):
            st.markdown('**Student-facing message:**')
            student_msg = {
                'block': '"Your comment was not posted because it may not follow our community guidelines. '
                         'Please rephrase respectfully and try again."',
                'review': '"Your comment is being reviewed by your educator and will appear shortly."',
            }[action]
            st.code(student_msg, language=None)
