"""
Model Insights — covers the brief's requirement to display
"data insights, model performance metrics, and sample test cases".
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd
import streamlit as st

from utils import (
    LABELS, LABEL_DISPLAY,
    load_metrics, model_available, model_missing_warning,
    predict_one, overall_toxicity_score, render_label_bars,
)

st.set_page_config(page_title='Model Insights', page_icon='📈', layout='wide')

st.title('📈 Model Insights')
st.caption('Training metrics, per-label performance, and sample predictions')

if not model_available():
    model_missing_warning()
    st.stop()

metrics = load_metrics()

# --------------------------------------------------------------------- #
# Headline metrics                                                      #
# --------------------------------------------------------------------- #

if not metrics:
    st.warning(
        'model_metrics.json not found in `models/` — only live predictions will be available below. '
        'Re-export from the Colab notebook to populate this page.'
    )
else:
    primary_split = metrics.get('primary_split', 'val')

    st.markdown(f'### Headline performance ({primary_split} set)')
    c1, c2, c3, c4 = st.columns(4)
    c1.metric('Mean AUC', f"{metrics.get('mean_auc', 0):.4f}")
    cfg = metrics.get('config', {})
    c2.metric('Train size', f"{cfg.get('train_size', 0):,}")
    c3.metric('Val size', f"{cfg.get('val_size', 0):,}")
    c4.metric('Test size', f"{cfg.get('test_size', 0):,}")

    # --- per-label table ---
    st.markdown('### Per-label scores')
    per_label = metrics.get('per_label', {})
    if per_label:
        rows = []
        for label in LABELS:
            r = per_label.get(label, {})
            rows.append({
                'Category': LABEL_DISPLAY[label],
                'AUC': r.get('auc', None),
                'Precision @ 0.5': r.get('precision', None),
                'Recall @ 0.5': r.get('recall', None),
                'Support': r.get('support', None),
            })
        df_metrics = pd.DataFrame(rows)
        st.dataframe(
            df_metrics.style.format({
                'AUC': '{:.4f}',
                'Precision @ 0.5': '{:.4f}',
                'Recall @ 0.5': '{:.4f}',
                'Support': '{:,}',
            }),
            use_container_width=True,
            hide_index=True,
        )

    # --- training curves ---
    history = metrics.get('history', {})
    if history:
        st.markdown('### Training curves')
        df_hist = pd.DataFrame(history)
        df_hist.index.name = 'epoch'
        df_hist.index += 1

        col1, col2, col3 = st.columns(3)
        with col1:
            st.markdown('**Loss**')
            st.line_chart(df_hist[[c for c in df_hist.columns if 'loss' in c]])
        with col2:
            st.markdown('**Accuracy**')
            acc_cols = [c for c in df_hist.columns if 'accuracy' in c]
            if acc_cols:
                st.line_chart(df_hist[acc_cols])
        with col3:
            st.markdown('**AUC**')
            auc_cols = [c for c in df_hist.columns if 'auc' in c]
            if auc_cols:
                st.line_chart(df_hist[auc_cols])

    # --- val vs test side-by-side ---
    if metrics.get('test_results') and metrics.get('val_results'):
        st.markdown('### Validation vs Test')
        st.caption(
            'Honest generalization check: does test-set performance match validation? '
            'Large gaps suggest overfitting to the val set used for early stopping.'
        )
        compare_rows = []
        for label in LABELS:
            v = metrics['val_results'].get(label, {})
            t = metrics['test_results'].get(label, {})
            compare_rows.append({
                'Category': LABEL_DISPLAY[label],
                'Val AUC': v.get('auc', None),
                'Test AUC': t.get('auc', None),
                'Δ (test − val)': (t.get('auc', 0) - v.get('auc', 0))
                                  if v.get('auc') is not None and t.get('auc') is not None else None,
            })
        st.dataframe(
            pd.DataFrame(compare_rows).style.format({
                'Val AUC': '{:.4f}',
                'Test AUC': '{:.4f}',
                'Δ (test − val)': '{:+.4f}',
            }),
            use_container_width=True,
            hide_index=True,
        )

# --------------------------------------------------------------------- #
# Live sample tests                                                     #
# --------------------------------------------------------------------- #

st.markdown('---')
st.markdown('### Sample predictions (live)')
st.caption('Quick sanity check on hand-picked comments covering all categories.')

SAMPLES = [
    ('Clean', 'Thanks for sharing, this was really informative.'),
    ('Polite disagreement', "I don't fully agree but I see your point."),
    ('Insult', 'You are an absolute idiot and I cannot stand you.'),
    ('Obscene', 'This is total f***ing garbage what a stupid waste.'),
    ('Threat', 'I am going to find you and make you pay for this.'),
    ('Identity hate', "People like you don't belong in this country."),
    ('Severe combined', "Shut up you stupid moron, nobody cares what you think."),
]

if st.button('▶️ Run sample predictions'):
    rows = []
    for tag, text in SAMPLES:
        pred = predict_one(text)
        rows.append({
            'Tag': tag,
            'Comment': text,
            'Score': overall_toxicity_score(pred),
            **{LABEL_DISPLAY[k]: v for k, v in pred.items()},
        })
    df_samp = pd.DataFrame(rows)
    st.dataframe(
        df_samp.style.format({
            'Score': '{:.3f}',
            **{LABEL_DISPLAY[l]: '{:.3f}' for l in LABELS},
        }),
        use_container_width=True,
        hide_index=True,
    )
