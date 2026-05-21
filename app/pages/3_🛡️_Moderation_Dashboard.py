"""
Business Case 3 — Content Moderation Services
Triage queue that auto-buckets comments into Approve / Review / Remove.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd
import streamlit as st

from utils import (
    LABELS, LABEL_DISPLAY,
    SAFE_THRESHOLD, TOXIC_THRESHOLD,
    build_predictions_df,
    model_available, model_missing_warning,
)

st.set_page_config(page_title='Moderation Dashboard', page_icon='🛡️', layout='wide')

st.title('🛡️ Moderation Dashboard')
st.caption('Business Case 3: Content Moderation Services — automated triage queue')
st.markdown(
    '> *Moderation-as-a-service companies (e.g. Two Hat, Hive, ActiveFence) split '
    'incoming content into auto-decided buckets and only escalate the uncertain '
    'middle band to human reviewers — this is the dashboard view of that workflow.*'
)

if not model_available():
    model_missing_warning()
    st.stop()

# --------------------------------------------------------------------- #
# Input source                                                          #
# --------------------------------------------------------------------- #

st.markdown('### Comment source')

source = st.radio(
    'Where are the comments coming from?',
    ['Paste comments', 'Upload CSV'],
    horizontal=True,
)

comments: list[str] = []

if source == 'Paste comments':
    text_block = st.text_area(
        'One comment per line',
        height=180,
        placeholder='Paste a batch of comments here, one per line...',
        value=(
            'Thanks for the helpful tutorial!\n'
            'You are an idiot and everyone here hates you\n'
            'I do not really agree with the analysis here\n'
            'Go kill yourself, nobody likes you\n'
            'Great article, learned a lot\n'
            'Stupid people like you should be banned from the internet'
        ),
    )
    if text_block.strip():
        comments = [c.strip() for c in text_block.splitlines() if c.strip()]
else:
    f = st.file_uploader('Upload CSV', type=['csv'])
    if f:
        df_in = pd.read_csv(f)
        col = st.selectbox('Comment column', df_in.columns.tolist())
        comments = df_in[col].fillna('').astype(str).tolist()

if not comments:
    st.info('Add some comments above to populate the moderation queue.')
    st.stop()

# --------------------------------------------------------------------- #
# Score                                                                 #
# --------------------------------------------------------------------- #

with st.spinner(f'Scoring {len(comments)} comments...'):
    results = build_predictions_df(comments)

# --------------------------------------------------------------------- #
# Summary metrics                                                       #
# --------------------------------------------------------------------- #

st.markdown('### Triage summary')

total = len(results)
n_safe = int((results['verdict'] == 'safe').sum())
n_review = int((results['verdict'] == 'review').sum())
n_toxic = int((results['verdict'] == 'toxic').sum())

c1, c2, c3, c4 = st.columns(4)
c1.metric('Total comments', total)
c2.metric('✅ Auto-approve', n_safe, f'{n_safe/total*100:.0f}%')
c3.metric('⚠️ Send to human', n_review, f'{n_review/total*100:.0f}%')
c4.metric('🚫 Auto-remove', n_toxic, f'{n_toxic/total*100:.0f}%')

st.markdown('---')

# --------------------------------------------------------------------- #
# Three-column triage queue                                             #
# --------------------------------------------------------------------- #

st.markdown('### Triage queue')
st.caption(
    f'Tiers: score < {SAFE_THRESHOLD} → auto-approve · '
    f'{SAFE_THRESHOLD}–{TOXIC_THRESHOLD} → review · ≥ {TOXIC_THRESHOLD} → auto-remove'
)


def render_card(row, color: str, bg: str):
    triggered = [LABEL_DISPLAY[l] for l in LABELS if row[l] >= 0.5]
    tags_html = ''.join(
        f'<span style="background:{color}22; color:{color}; padding:2px 8px; '
        f'border-radius:10px; font-size:11px; margin-right:4px;">{t}</span>'
        for t in triggered
    )
    comment_preview = str(row['comment'])[:280]
    if len(str(row['comment'])) > 280:
        comment_preview += '...'

    st.markdown(
        f"""
        <div style="background:{bg}; border-left:4px solid {color};
                    padding:10px 14px; margin-bottom:8px; border-radius:6px;">
            <div style="font-size:13px; color:#333; line-height:1.4;">{comment_preview}</div>
            <div style="margin-top:6px; font-size:11px; color:#666;">
                Score: <b>{row['toxicity_score']:.3f}</b> &nbsp; {tags_html}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


col_approve, col_review, col_remove = st.columns(3)

with col_approve:
    st.markdown(f'#### ✅ Auto-approve ({n_safe})')
    subset = results[results['verdict'] == 'safe'].sort_values('toxicity_score')
    for _, row in subset.head(50).iterrows():
        render_card(row, '#2e7d32', '#e8f5e9')
    if len(subset) > 50:
        st.caption(f'…and {len(subset) - 50} more')

with col_review:
    st.markdown(f'#### ⚠️ Send to human ({n_review})')
    subset = results[results['verdict'] == 'review'].sort_values('toxicity_score', ascending=False)
    for _, row in subset.head(50).iterrows():
        render_card(row, '#ef6c00', '#fff3e0')
    if len(subset) > 50:
        st.caption(f'…and {len(subset) - 50} more')

with col_remove:
    st.markdown(f'#### 🚫 Auto-remove ({n_toxic})')
    subset = results[results['verdict'] == 'toxic'].sort_values('toxicity_score', ascending=False)
    for _, row in subset.head(50).iterrows():
        render_card(row, '#c62828', '#ffebee')
    if len(subset) > 50:
        st.caption(f'…and {len(subset) - 50} more')

# --------------------------------------------------------------------- #
# Per-category breakdown                                                #
# --------------------------------------------------------------------- #

st.markdown('---')
st.markdown('### Category breakdown')

cat_counts = (results[LABELS] >= 0.5).sum().sort_values(ascending=False)
cat_df = pd.DataFrame({
    'Category': [LABEL_DISPLAY[l] for l in cat_counts.index],
    'Triggered count': cat_counts.values,
    'Share of total': [f'{c/total*100:.1f}%' for c in cat_counts.values],
})
st.dataframe(cat_df, use_container_width=True, hide_index=True)
