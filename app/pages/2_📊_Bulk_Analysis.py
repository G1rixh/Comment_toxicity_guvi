"""
Business Case 2 — Online Forums & Communities
Bulk upload of CSV comments for batch toxicity scoring.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import io
import pandas as pd
import streamlit as st

from utils import (
    LABELS, build_predictions_df,
    model_available, model_missing_warning,
)

st.set_page_config(page_title='Bulk CSV Moderation', page_icon='📊', layout='wide')

st.title('📊 Bulk CSV Moderation')
st.caption('Business Case 2: Online Forums & Communities — moderate user-generated content at scale')
st.markdown(
    '> *Discourse forums, subreddit moderators, and community platforms can run '
    'this on a daily/hourly export of new posts to triage moderation effort.*'
)

if not model_available():
    model_missing_warning()
    st.stop()

# --------------------------------------------------------------------- #
# Input                                                                 #
# --------------------------------------------------------------------- #

st.markdown('### 1. Upload comments')
st.markdown(
    'Upload a CSV with a `comment` column (other columns will be preserved). '
    'A sample file is included at `assets/sample_comments.csv`.'
)

uploaded = st.file_uploader('Upload CSV', type=['csv'])

text_column = None
df_in: pd.DataFrame | None = None

if uploaded is not None:
    try:
        df_in = pd.read_csv(uploaded)
    except Exception as e:
        st.error(f'Could not read CSV: {e}')
        st.stop()

    st.success(f'Loaded {len(df_in)} rows.')
    st.dataframe(df_in.head(5), use_container_width=True)

    # Auto-detect comment column
    candidates = [c for c in df_in.columns if c.lower() in ('comment', 'comment_text', 'text', 'message', 'body')]
    default_index = df_in.columns.tolist().index(candidates[0]) if candidates else 0
    text_column = st.selectbox(
        'Which column contains the comment text?',
        df_in.columns.tolist(),
        index=default_index,
    )

    max_rows = st.number_input(
        'Limit to first N rows (0 = all)', min_value=0, max_value=10000, value=0, step=50
    )

    run = st.button('🔍 Run bulk analysis', type='primary')

    if run:
        sample = df_in.copy()
        if max_rows > 0:
            sample = sample.head(max_rows)

        texts = sample[text_column].fillna('').astype(str).tolist()

        progress = st.progress(0.0, text='Scoring...')
        # Predict in chunks for progress feedback
        chunk_size = 200
        all_chunks: list[pd.DataFrame] = []
        for i in range(0, len(texts), chunk_size):
            chunk = texts[i : i + chunk_size]
            all_chunks.append(build_predictions_df(chunk))
            progress.progress(min(1.0, (i + chunk_size) / len(texts)),
                              text=f'Scored {min(i + chunk_size, len(texts))} / {len(texts)}')
        progress.empty()

        results = pd.concat(all_chunks, ignore_index=True)
        # Merge back original columns (other than the text col)
        extra_cols = [c for c in sample.columns if c != text_column]
        for c in extra_cols:
            results[c] = sample[c].reset_index(drop=True)
        # Reorder
        score_cols = ['toxicity_score', 'verdict', 'suggested_action'] + LABELS
        results = results[['comment'] + score_cols + extra_cols]

        st.session_state['bulk_results'] = results
        st.success(f'Done. Scored {len(results)} comments.')

# --------------------------------------------------------------------- #
# Results                                                               #
# --------------------------------------------------------------------- #

if 'bulk_results' in st.session_state:
    results = st.session_state['bulk_results']

    st.markdown('### 2. Summary')

    counts = results['verdict'].value_counts()
    c1, c2, c3, c4 = st.columns(4)
    c1.metric('Total', len(results))
    c2.metric('✅ Safe', int(counts.get('safe', 0)))
    c3.metric('⚠️ Review', int(counts.get('review', 0)))
    c4.metric('🚫 Toxic', int(counts.get('toxic', 0)))

    # Per-label bar chart
    label_hits = (results[LABELS] >= 0.5).sum().sort_values(ascending=False)
    if label_hits.sum() > 0:
        st.bar_chart(label_hits, height=240)

    # --- filters ---
    st.markdown('### 3. Filter & explore')
    f1, f2, f3 = st.columns([1, 1, 2])
    verdict_filter = f1.multiselect('Verdict', ['safe', 'review', 'toxic'],
                                     default=['review', 'toxic'])
    label_filter = f2.multiselect('Triggered labels', LABELS)
    min_score = f3.slider('Minimum toxicity score', 0.0, 1.0, 0.0, 0.05)

    filt = results[results['verdict'].isin(verdict_filter)]
    filt = filt[filt['toxicity_score'] >= min_score]
    if label_filter:
        mask = filt[label_filter].max(axis=1) >= 0.5
        filt = filt[mask]

    st.markdown(f'**{len(filt)} of {len(results)} comments match.**')

    # Display with formatting
    display_cols = ['comment', 'verdict', 'suggested_action', 'toxicity_score'] + LABELS
    st.dataframe(
        filt[display_cols].style.format({c: '{:.3f}' for c in ['toxicity_score'] + LABELS}),
        use_container_width=True,
        height=420,
    )

    # --- download ---
    st.markdown('### 4. Export')
    buf = io.StringIO()
    filt.to_csv(buf, index=False)
    st.download_button(
        '⬇️ Download filtered results (CSV)',
        buf.getvalue(),
        file_name='toxicity_predictions.csv',
        mime='text/csv',
    )

# --------------------------------------------------------------------- #
# Sidebar info                                                          #
# --------------------------------------------------------------------- #

with st.sidebar:
    st.markdown('### CSV format')
    st.code('comment,user_id,timestamp\n"Great post!",u1,2024-01-01\n"You are dumb",u2,2024-01-01', language='csv')
    st.caption('Only the `comment` column is required. Other columns are passed through.')
