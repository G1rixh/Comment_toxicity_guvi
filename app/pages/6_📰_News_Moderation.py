"""
Business Case 6 — News Websites and Media Outlets
Article-level moderation with auto-hide / escalate / approve workflows.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from datetime import datetime

import pandas as pd
import streamlit as st

from utils import (
    LABELS, LABEL_DISPLAY,
    build_predictions_df,
    model_available, model_missing_warning,
)

st.set_page_config(page_title='News Comment Moderator', page_icon='📰', layout='wide')

st.title('📰 News Comment Moderator')
st.caption('Business Case 6: News Websites and Media Outlets')
st.markdown(
    '> *News comment sections deal with high volume, time pressure, and reputational '
    'risk. This view simulates how a newsroom would moderate a single article\'s '
    'comments — with auto-hide, escalate, and approve workflows.*'
)

if not model_available():
    model_missing_warning()
    st.stop()

# --------------------------------------------------------------------- #
# Article metadata                                                      #
# --------------------------------------------------------------------- #

st.markdown('### Article context')
col1, col2 = st.columns(2)
with col1:
    article_title = st.text_input('Article headline',
                                   value='Government Announces New Tax Reform Package')
with col2:
    article_topic = st.selectbox('Topic', ['Politics', 'Sports', 'Tech', 'Business', 'Opinion', 'Other'])

# Sensitivity per topic (politics gets stricter scrutiny by default)
TOPIC_SENSITIVITY = {
    'Politics':  {'hide': 0.55, 'escalate': 0.35},
    'Opinion':   {'hide': 0.55, 'escalate': 0.35},
    'Sports':    {'hide': 0.65, 'escalate': 0.45},
    'Tech':      {'hide': 0.65, 'escalate': 0.45},
    'Business':  {'hide': 0.60, 'escalate': 0.40},
    'Other':     {'hide': 0.60, 'escalate': 0.40},
}
cfg = TOPIC_SENSITIVITY[article_topic]
st.caption(
    f'Sensitivity for **{article_topic}**: hide ≥ {cfg["hide"]} · escalate ≥ {cfg["escalate"]}'
)

# --------------------------------------------------------------------- #
# Comments input                                                        #
# --------------------------------------------------------------------- #

st.markdown('### Comments on this article')

SAMPLE = (
    'Finally, some sensible policy from this government.\n'
    'These crooks will steal our money as usual\n'
    'I think the timing is questionable but the direction is right\n'
    'Anyone who supports this party is a complete moron\n'
    'Worth reading the full document before forming an opinion\n'
    'The minister should be shot for proposing this\n'
    'Good analysis, thanks for the breakdown\n'
    'Typical handout to the rich, normal people get nothing\n'
    'These people from [region] never contribute anything to this country anyway\n'
    'I disagree but the economic argument is interesting'
)

raw = st.text_area('One comment per line', height=240, value=SAMPLE)

if st.button('🔍 Moderate comments', type='primary'):

    comments = [c.strip() for c in raw.splitlines() if c.strip()]
    if not comments:
        st.warning('Paste some comments to moderate.')
        st.stop()

    with st.spinner(f'Moderating {len(comments)} comments...'):
        results = build_predictions_df(comments)

    # Apply topic-specific moderation
    def decide_news(score: float, identity_hate: float, threat: float) -> str:
        if identity_hate >= 0.5 or threat >= 0.5:
            return 'hide'
        if score >= cfg['hide']:
            return 'hide'
        if score >= cfg['escalate']:
            return 'escalate'
        return 'approve'

    results['news_action'] = results.apply(
        lambda r: decide_news(r['toxicity_score'], r['identity_hate'], r['threat']),
        axis=1,
    )

    # --------------------------------------------------------------- #
    # Article header                                                  #
    # --------------------------------------------------------------- #

    n_total = len(results)
    n_approve = int((results['news_action'] == 'approve').sum())
    n_escalate = int((results['news_action'] == 'escalate').sum())
    n_hide = int((results['news_action'] == 'hide').sum())

    st.markdown(
        f"""
        <div style="background:#fafafa; padding:16px 20px; border-radius:10px;
                    border:1px solid #e0e0e0; margin: 14px 0;">
            <div style="font-size:11px; color:#888; text-transform:uppercase;
                        letter-spacing:1px;">{article_topic} · {datetime.now():%Y-%m-%d}</div>
            <div style="font-size:22px; font-weight:600; margin-top:4px; color:#222;">
                {article_title}
            </div>
            <div style="font-size:13px; color:#666; margin-top:8px;">
                💬 {n_total} comments
                &nbsp;·&nbsp; ✅ {n_approve} approved
                &nbsp;·&nbsp; ⚠️ {n_escalate} escalated
                &nbsp;·&nbsp; 🚫 {n_hide} hidden
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # --------------------------------------------------------------- #
    # Three-tab moderation queue                                      #
    # --------------------------------------------------------------- #

    tab1, tab2, tab3 = st.tabs([
        f'✅ Approved ({n_approve})',
        f'⚠️ Escalated ({n_escalate})',
        f'🚫 Hidden ({n_hide})',
    ])

    def render_news_comment(row, accent: str):
        triggered = [LABEL_DISPLAY[l] for l in LABELS if row[l] >= 0.5]
        meta = f'Score: {row["toxicity_score"]:.3f}'
        if triggered:
            meta += f' · {", ".join(triggered)}'
        st.markdown(
            f"""
            <div style="border-left:3px solid {accent};
                        padding:10px 14px; margin:8px 0;
                        background:#fbfbfb; border-radius:4px;">
                <div style="font-size:14px; color:#222; line-height:1.5;">
                    {row['comment']}
                </div>
                <div style="font-size:11px; color:#888; margin-top:6px;">{meta}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with tab1:
        st.caption('Published on-site. Visible to readers.')
        subset = results[results['news_action'] == 'approve']
        if subset.empty:
            st.info('No approved comments.')
        for _, row in subset.iterrows():
            render_news_comment(row, '#2e7d32')

    with tab2:
        st.caption(
            'Held in moderation queue. A newsroom moderator reviews these — context '
            '(sarcasm, political rhetoric) matters and the model is not the final judge.'
        )
        subset = results[results['news_action'] == 'escalate'].sort_values('toxicity_score',
                                                                            ascending=False)
        if subset.empty:
            st.info('Nothing escalated. Queue is clear.')
        for _, row in subset.iterrows():
            render_news_comment(row, '#ef6c00')

    with tab3:
        st.caption(
            'Auto-hidden. Reader sees "Comment hidden by moderator". Author is notified.'
        )
        subset = results[results['news_action'] == 'hide'].sort_values('toxicity_score',
                                                                       ascending=False)
        if subset.empty:
            st.info('No comments hidden.')
        for _, row in subset.iterrows():
            render_news_comment(row, '#c62828')

    # --------------------------------------------------------------- #
    # Reporter summary export                                         #
    # --------------------------------------------------------------- #

    st.markdown('### Editor summary export')

    summary = (
        f"Article: {article_title}\n"
        f"Topic: {article_topic}\n"
        f"Comments processed: {n_total}\n"
        f"Approved: {n_approve} ({n_approve/n_total:.1%})\n"
        f"Escalated to human: {n_escalate} ({n_escalate/n_total:.1%})\n"
        f"Auto-hidden: {n_hide} ({n_hide/n_total:.1%})\n"
        f"\nTop triggered categories:\n"
        + '\n'.join(
            f'  - {LABEL_DISPLAY[l]}: {int((results[l] >= 0.5).sum())}'
            for l in LABELS
            if (results[l] >= 0.5).any()
        )
    )
    st.code(summary, language=None)
