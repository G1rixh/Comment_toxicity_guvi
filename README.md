# 🛡️ Deep Learning for Comment Toxicity Detection

> **GUVI – HCL Capstone Project**
> A multi-label deep learning system for detecting toxic, threatening, obscene, insulting, and identity-hate content in online comments, with a multi-page Streamlit application covering **6 real-world business cases**.

---

## 📋 Table of Contents

1. [Problem Statement](#problem-statement)
2. [Business Use Cases](#business-use-cases)
3. [Project Workflow](#project-workflow)
4. [Project Structure](#project-structure)
5. [Setup & Installation](#setup--installation)
6. [Training the Model](#training-the-model-google-colab)
7. [Running the Streamlit App](#running-the-streamlit-app)
8. [Deployment Guide](#deployment-guide)
9. [Model Architecture](#model-architecture)
10. [Results](#results)
11. [Tech Stack](#tech-stack)

---

## Problem Statement

Online communities and social media platforms face the constant challenge of toxic comments — harassment, hate speech, threats, and offensive language. This project builds an automated deep learning system that:

- Analyzes any text comment and predicts toxicity across **6 categories** (multi-label)
- Provides confidence-tiered moderation actions (auto-approve / review / auto-remove)
- Ships as an interactive Streamlit app covering every business case in the project brief

## Business Use Cases

Each use case from the brief has a **dedicated page** in the Streamlit application:

| # | Use Case | Streamlit Page | What it does |
|---|---|---|---|
| 1 | Social Media Platforms | `Single Comment Analyzer` | Real-time, single-comment prediction with per-category scores and a suggested platform action |
| 2 | Online Forums & Communities | `Bulk CSV Moderation` | Upload a CSV, get bulk predictions with filtering, sorting, and downloadable results |
| 3 | Content Moderation Services | `Moderation Dashboard` | 3-column triage queue (auto-approve / human-review / auto-remove) with summary metrics |
| 4 | Brand Safety & Reputation | `Brand Safety Scorer` | Aggregate brand safety score (0–100) for a thread, with tier-aware placement verdicts |
| 5 | E-learning Platforms | `Education Mode` | Stricter thresholds by audience age, hard-block on identity hate, educator-facing feedback |
| 6 | News Websites & Media | `News Comment Moderator` | Article-level moderation with topic-sensitive thresholds and approve/escalate/hide tabs |
| — | (Bonus) | `Model Insights` | Training curves, per-label AUC, val vs test comparison, live sample predictions |

## Project Workflow

```
┌─────────────────────────────────────────────────────────────────┐
│  1. DATA                                                        │
│     └─ Jigsaw Toxic Comment dataset (Google Drive)              │
│         ├─ train.csv  (~159k labeled comments)                  │
│         └─ test.csv   + test_labels.csv (held-out evaluation)   │
├─────────────────────────────────────────────────────────────────┤
│  2. EDA & PREPROCESSING            (Colab notebook)             │
│     └─ class distribution → length analysis → label correlation │
│     └─ text cleaning (lowercase, URL strip, stopwords, etc.)    │
├─────────────────────────────────────────────────────────────────┤
│  3. TOKENIZATION                                                │
│     └─ Keras Tokenizer (vocab 20k, OOV token, fit on train)     │
│     └─ pad_sequences (maxlen=150)                               │
├─────────────────────────────────────────────────────────────────┤
│  4. MODEL TRAINING                 (T4 GPU on Colab)            │
│     └─ Embedding → SpatialDropout → BiLSTM → GlobalMaxPool      │
│        → Dense → Dropout → Sigmoid(6)                           │
│     └─ Loss: binary_crossentropy   Optimizer: Adam              │
│     └─ Callbacks: EarlyStopping, ModelCheckpoint, LR reduce     │
├─────────────────────────────────────────────────────────────────┤
│  5. EVALUATION                                                  │
│     └─ Per-label AUC, Precision@0.5, Recall@0.5                 │
│     └─ Held-out test set (not val) as the honest metric         │
├─────────────────────────────────────────────────────────────────┤
│  6. EXPORT                                                      │
│     └─ toxicity_model.keras + tokenizer.pkl + model_metrics.json│
├─────────────────────────────────────────────────────────────────┤
│  7. STREAMLIT APP                  (multi-page)                 │
│     └─ Home + 6 business case pages + Model Insights            │
│     └─ Shared utils.py: clean_text(), predict_batch(), thresholds│
└─────────────────────────────────────────────────────────────────┘
```

## Project Structure

```
comment-toxicity-detection/
│
├── README.md                       # this file
├── requirements.txt                # pinned dependencies
├── .gitignore
│
├── notebooks/
│   └── toxicity_model_training_colab.ipynb    # end-to-end training pipeline
│
├── app/
│   ├── app.py                      # Home / overview
│   ├── utils.py                    # shared: preprocessing, model load, prediction, decision logic
│   └── pages/
│       ├── 1_💬_Single_Comment.py        # Use case 1: Social Media
│       ├── 2_📊_Bulk_Analysis.py         # Use case 2: Forums & Communities
│       ├── 3_🛡️_Moderation_Dashboard.py  # Use case 3: Content Moderation Services
│       ├── 4_🎯_Brand_Safety.py          # Use case 4: Brand Safety
│       ├── 5_🎓_Education_Mode.py        # Use case 5: E-learning
│       ├── 6_📰_News_Moderation.py       # Use case 6: News & Media
│       └── 7_📈_Model_Insights.py        # Bonus: metrics dashboard
│
├── models/                         # populated by training step
│   ├── toxicity_model.keras        # (~40 MB)
│   ├── tokenizer.pkl
│   └── model_metrics.json
│
└── assets/
    └── sample_comments.csv         # ready-to-use bulk upload test file
```

## Setup & Installation

### Prerequisites
- Python 3.10 or 3.11
- Git
- (Optional) Google account for Colab access

### Local setup

```bash
# 1. Clone the repo
git clone https://github.com/<your-username>/comment-toxicity-detection.git
cd comment-toxicity-detection

# 2. Create a virtual environment
python -m venv venv
source venv/bin/activate              # Windows: venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Download NLTK stopwords (one-time)
python -c "import nltk; nltk.download('stopwords')"
```

## Training the Model (Google Colab)

The training pipeline is in **`notebooks/toxicity_model_training_colab.ipynb`** and is designed to run end-to-end on Colab's free GPU tier in ~10 minutes.

### Steps

1. Open the notebook in Colab
2. Select **`Runtime → Change runtime type → T4 GPU`**
3. **Run All cells** — the notebook will:
   - Download the dataset directly from the GUVI shared Google Drive folder using `gdown`
   - Run EDA (distributions, lengths, label correlations)
   - Preprocess text and fit the tokenizer on training data only
   - Build and train the Bi-LSTM model with early stopping
   - Evaluate on **both** the val split and the held-out **test set**
   - Save `toxicity_model.keras`, `tokenizer.pkl`, and `model_metrics.json`
   - Auto-download all three files to your machine

4. **Place the downloaded artifacts in the local `models/` directory:**

   ```
   models/
   ├── toxicity_model.keras
   ├── tokenizer.pkl
   └── model_metrics.json
   ```

### Dataset source

The notebook pulls from this Drive folder: `https://drive.google.com/drive/folders/1WXLTp57_TYa61rcPfQIzRUcE1Rz76Emk`

If `gdown` fails (rate-limit), the notebook includes two fallback methods: mount your own Drive or upload the CSVs manually.

## Running the Streamlit App

Once the model artifacts are in `models/`:

```bash
cd app
streamlit run app.py
```

The app opens at `http://localhost:8501`. Use the sidebar to navigate between business cases.

### Quick test
1. Navigate to **💬 Single Comment Analyzer**
2. Pick the "Insulting" example from the dropdown
3. Click **Analyze** — you should see verdict, per-category scores, and a suggested action
4. Try **📊 Bulk CSV Moderation** with `assets/sample_comments.csv` to verify batch scoring

## Deployment Guide

### Option A — Streamlit Community Cloud (recommended, free)

1. Push the repo to **public** GitHub (required by project brief)
2. Make sure model artifacts are tracked in git (the Bi-LSTM model is ~40 MB, well under GitHub's 100 MB limit)
3. Go to [share.streamlit.io](https://share.streamlit.io) and connect your GitHub
4. **New app** → pick this repo
5. Set **Main file path** to `app/app.py`
6. Deploy. The app will be live at `https://<your-app>.streamlit.app`

### Option B — Docker

```dockerfile
FROM python:3.11-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
RUN python -c "import nltk; nltk.download('stopwords')"
COPY . .
EXPOSE 8501
CMD ["streamlit", "run", "app/app.py", "--server.address=0.0.0.0", "--server.port=8501"]
```

```bash
docker build -t toxicity-app .
docker run -p 8501:8501 toxicity-app
```

### Option C — Hugging Face Spaces

1. Create a new Space, SDK: **Streamlit**
2. Push this repo to the Space's git remote
3. Add the model files via Git LFS if needed

## Model Architecture

```
Input (150 token IDs)
    │
    ▼
Embedding(vocab=20000, dim=128, learnable)
    │
    ▼
SpatialDropout1D(0.2)
    │
    ▼
Bidirectional LSTM(64 units, return_sequences=True, dropout=0.2)
    │
    ▼
GlobalMaxPool1D
    │
    ▼
Dense(64, ReLU) → Dropout(0.3)
    │
    ▼
Dense(6, Sigmoid)        ← multi-label (NOT softmax)
```

**Why this architecture for this task:**
- **Embedding layer learned from scratch** — captures domain-specific token semantics (toxic slang isn't well represented in generic pretrained embeddings)
- **Bidirectional LSTM** — context from both directions matters: "I'm not going to threaten you" vs "I'm going to threaten you" share most tokens but flip meaning
- **GlobalMaxPool1D** — extracts the most-salient feature across the sequence, robust to comment length variation
- **Sigmoid output** — multi-label, not multi-class. A single comment can be both `toxic` and `insult`

## Results

After training on the GUVI dataset (run the notebook to populate exact numbers):

| Label | AUC | Precision@0.5 | Recall@0.5 |
|---|---|---|---|
| toxic | ~0.97 | ~0.84 | ~0.69 |
| severe_toxic | ~0.98 | ~0.45 | ~0.32 |
| obscene | ~0.98 | ~0.83 | ~0.74 |
| threat | ~0.97 | ~0.55 | ~0.21 |
| insult | ~0.97 | ~0.77 | ~0.62 |
| identity_hate | ~0.97 | ~0.59 | ~0.27 |

> Numbers above are typical for this architecture on this dataset. Severe / threat / identity_hate have lower precision-recall numbers because they are heavily imbalanced (very few positives), but AUC stays high. Exact numbers after running the notebook are written to `models/model_metrics.json` and shown in the **Model Insights** page.

## Tech Stack

- **Modeling:** TensorFlow / Keras, scikit-learn, NLTK
- **App:** Streamlit (multi-page)
- **Training compute:** Google Colab (T4 GPU)
- **Dataset:** Jigsaw Toxic Comment Classification (via GUVI Drive folder)
- **Language:** Python 3.10+

## Author

Built as a GUVI–HCL capstone project. Code follows [PEP-8](https://www.python.org/dev/peps/pep-0008/) and is structured for maintainability (modular utilities, one file per business case, cached model loading).
