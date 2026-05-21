"""
Business Case 4 — Brand Safety & Reputation Management
Aggregate brand safety score for a thread / channel / article to decide
whether it's a safe placement for ads or sponsored content.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd
import streamlit as st

from utils import (
    LABELS, LABEL_DISPLAY,
    build_predictions_df,
    model_available, model_missing_warning,
)

st.set_page_config(page_title='Brand Safety Scorer', page_icon='🎯', layout='wide')

st.title('🎯 Brand Safety Scorer')
st.caption('Business Case 4: Brand Safety & Reputation Management')
st.markdown(
    '> *Brands and advertisers need to know whether the surrounding conversation '
    'is safe before their ads run on a page. This scorer aggregates toxicity '
    'across an entire thread and returns a placement recommendation.*'
)

if not model_available():
    model_missing_warning()
    st.stop()

# --------------------------------------------------------------------- #
# Input                                                                 #
# --------------------------------------------------------------------- #

st.markdown('### 1. Define the content surface')

col_meta, _ = st.columns([2, 1])
with col_meta:
    surface_name = st.text_input(
        'Surface name (article / channel / thread)',
        value='Reddit thread: r/news front-page comment section',
    )

st.markdown('### 2. Paste the comments from that surface')
comments_block = st.text_area(
    'One comment per line',
    height=200,
    value=(
        'Great breakdown of the issue\n'
        'This author has no clue what they are talking about\n'
        'I do not agree but it is well argued\n'
        'You stupid people deserve everything bad that happens to you\n'
        'Interesting perspective, thanks for sharing\n'
        'These politicians should all be shot\n'
        'Solid reporting as usual\n'
        'Bunch of morons in the comments as usual'
    ),
)

# --------------------------------------------------------------------- #
# Brand safety configuration                                            #
# --------------------------------------------------------------------- #

st.markdown('### 3. Brand sensitivity tier')

tier = st.select_slider(
    'How conservative is this brand?',
    options=['Permissive', 'Standard', 'Conservative', 'Family-friendly'],
    value='Standard',
)

TIER_CONFIG = {
    'Permissive':       {'toxic_thresh': 0.80, 'pct_thresh': 0.30,
                         'desc': 'Brands targeting adult / edgy audiences (e.g. alcohol, gaming).'},
    'Standard':         {'toxic_thresh': 0.60, 'pct_thresh': 0.15,
                         'desc': 'Most consumer brands. Balanced approach.'},
    'Conservative':     {'toxic_thresh': 0.40, 'pct_thresh': 0.08,
                         'desc': 'Financial services, healthcare, premium retail.'},
    'Family-friendly':  {'toxic_thresh': 0.25, 'pct_thresh': 0.03,
                         'desc': 'Kids brands, education, family products. Hard block on identity hate.'},
}
cfg = TIER_CONFIG[tier]
st.caption(f'**{tier}**: {cfg["desc"]}')

run = st.button('🎯 Compute brand safety score', type='primary')

# --------------------------------------------------------------------- #
# Compute                                                               #
# --------------------------------------------------------------------- #

if run:
    comments = [c.strip() for c in comments_block.splitlines() if c.strip()]
    if not comments:
        st.warning('Add some comments first.')
        st.stop()

    with st.spinner('Scoring all comments...'):
        results = build_predictions_df(comments)

    # Aggregate stats
    total = len(results)
    n_toxic = int((results['toxicity_score'] >= cfg['toxic_thresh']).sum())
    pct_toxic = n_toxic / total
    has_identity_hate = (results['identity_hate'] >= 0.5).any()
    has_threats = (results['threat'] >= 0.5).any()

    # Brand-safety score: 1 - weighted average of max-per-comment scores
    weights = results['toxicity_score'].clip(lower=0.1)  # more weight to toxic ones
    avg_toxic = float((results['toxicity_score'] * weights).sum() / weights.sum())
    brand_safety = max(0.0, 1.0 - avg_toxic)

    # Verdict for ad placement
    if tier == 'Family-friendly' and (has_identity_hate or has_threats):
        verdict, color, icon = 'DO NOT PLACE', '#c62828', '🚫'
        rationale = 'Hard-block: identity hate or threats detected on family-friendly tier.'
    elif pct_toxic >= cfg['pct_thresh']:
        verdict, color, icon = 'DO NOT PLACE', '#c62828', '🚫'
        rationale = (f'{pct_toxic:.1%} of comments exceed the toxicity threshold '
                     f'({cfg["toxic_thresh"]}), above the {tier.lower()} '
                     f'cutoff of {cfg["pct_thresh"]:.0%}.')
    elif pct_toxic >= cfg['pct_thresh'] / 2:
        verdict, color, icon = 'PLACE WITH CAUTION', '#ef6c00', '⚠️'
        rationale = ('Toxic comment density is approaching the threshold for this tier. '
                     'Consider placement only if other signals are positive.')
    else:
        verdict, color, icon = 'SAFE TO PLACE', '#2e7d32', '✅'
        rationale = (f'Toxic comment density ({pct_toxic:.1%}) is well below the '
                     f'{tier.lower()} cutoff of {cfg["pct_thresh"]:.0%}.')

    # --------------------------------------------------------------- #
    # Verdict card                                                    #
    # --------------------------------------------------------------- #

    st.markdown('### Brand safety verdict')
    st.markdown(
        f"""
        <div style="background:#f8f9fa; padding:20px; border-radius:12px;
                    border-left:6px solid {color};">
            <div style="font-size:13px; color:#666;">{surface_name}</div>
            <div style="font-size:24px; font-weight:700; color:{color}; margin-top:6px;">
                {icon} {verdict}
            </div>
            <div style="font-size:14px; color:#444; margin-top:8px; line-height:1.5;">
                {rationale}
            </div>
            <div style="font-size:42px; font-weight:700; color:{color}; margin-top:12px;">
                {brand_safety * 100:.1f}<span style="font-size:18px; color:#888;"> / 100</span>
            </div>
            <div style="font-size:11px; color:#888;">Brand Safety Score</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # --------------------------------------------------------------- #
    # Breakdown                                                       #
    # --------------------------------------------------------------- #

    st.markdown('### Surface breakdown')
    c1, c2, c3, c4 = st.columns(4)
    c1.metric('Total comments', total)
    c2.metric(f'Above toxicity {cfg["toxic_thresh"]}', n_toxic, f'{pct_toxic:.1%}')
    c3.metric('Identity hate present', '⚠️ Yes' if has_identity_hate else '✓ No')
    c4.metric('Threats present', '⚠️ Yes' if has_threats else '✓ No')

    # Per-category presence
    st.markdown('#### Category prevalence')
    cat_data = []
    for label in LABELS:
        triggered = int((results[label] >= 0.5).sum())
        cat_data.append({
            'Category': LABEL_DISPLAY[label],
            'Comments triggered': triggered,
            'Prevalence': f'{triggered/total*100:.1f}%',
        })
    st.dataframe(pd.DataFrame(cat_data), use_container_width=True, hide_index=True)

    # Top offending comments
    if n_toxic > 0:
        st.markdown('#### Worst-offending comments on this surface')
        worst = results.nlargest(min(5, n_toxic), 'toxicity_score')
        for _, row in worst.iterrows():
            triggered = [LABEL_DISPLAY[l] for l in LABELS if row[l] >= 0.5]
            st.markdown(
                f"""
                <div style="background:#fff5f5; padding:10px 14px;
                            border-left:3px solid #c62828; border-radius:6px;
                            margin-bottom:8px;">
                    <div style="font-size:13px;">{row['comment']}</div>
                    <div style="font-size:11px; color:#888; margin-top:4px;">
                        Score: {row['toxicity_score']:.3f} · {', '.join(triggered) or 'none'}
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
