# Fake News Detection Using Machine Learning

An AI-powered web application that classifies news headlines and full articles as **REAL** or **FAKE** using Natural Language Processing (NLP), TF-IDF feature extraction, and Logistic Regression, complete with confidence scoring, n-gram explainability, SQLite detection history, and live model evaluation metrics.

## Project Structure

```text
fake-news-detection/
├── backend/
│   ├── app.py                # Starlette + Uvicorn API server & static frontend host
│   ├── history_store.py      # SQLite persistence for detection history
│   └── nlp_preprocess.py     # Shared NLP preprocessing (cleaning, stopwords, lemmatization)
├── dataset/
│   └── fake_or_real_news.csv # 6,335 labeled news articles (3,171 REAL / 3,164 FAKE)
├── frontend/
│   ├── index.html            # Responsive dashboard UI
│   ├── styles.css            # White & dark-blue modern theme
│   └── app.js                # Frontend state, API integration & animations
├── model/
│   ├── train_model.py        # Training & evaluation script
│   ├── fake_news_model.joblib
│   ├── tfidf_vectorizer.joblib
│   └── model_metrics.json    # Real test-set metrics & confusion matrix
└── requirements.txt
```

## Machine Learning Pipeline

1. **Dataset**: Uses `dataset/fake_or_real_news.csv` (6,335 articles), split into 80% training (5,068 articles) and 20% stratified test data (1,267 articles).
2. **NLP Preprocessing** (`backend/nlp_preprocess.py`):
   - Lowercasing, URL & HTML tag removal, non-alphabetic cleanup
   - English stopword removal (NLTK `stopwords`)
   - Lemmatization (NLTK `WordNetLemmatizer`)
3. **Feature Extraction**: `TfidfVectorizer(ngram_range=(1, 2), max_df=0.75, min_df=2, max_features=30000, sublinear_tf=True)`.
4. **Model Training & Comparison** (`model/train_model.py`):
   - **Logistic Regression** (selected for production; supports calibrated probability confidence scores via `predict_proba`) — **93.53% accuracy**, **0.9353 F1-score**.
   - **Multinomial Naive Bayes** (baseline comparison) — **90.69% accuracy**, **0.9069 F1-score**.

## Local Setup & Running Instructions

### 1. Navigate to the project folder
```bash
cd fake-news-detection
```

### 2. (Optional) Create & activate a virtual environment
```bash
python -m venv .venv
# Windows (PowerShell)
.\.venv\Scripts\Activate.ps1
# macOS / Linux
source .venv/bin/activate
```

### 3. Install Python dependencies
```bash
pip install -r requirements.txt
```

### 4. Download NLTK corpora (first-time setup)
```bash
python -c "import nltk; nltk.download('stopwords'); nltk.download('wordnet'); nltk.download('omw-1.4')"
```

### 5. Train & evaluate the ML model (optional if pre-trained `.joblib` files already exist)
```bash
python model/train_model.py
```

### 6. Start the web application
```bash
python backend/app.py
```
Or with auto-reload during development:
```bash
uvicorn backend.app:app --host 127.0.0.1 --port 8000 --reload
```

### 7. Open in your browser
Visit **http://127.0.0.1:8000**

## API Endpoints

- `GET /api/health` — Backend & model readiness check
- `GET /api/metrics` — Dataset statistics, model comparison, confusion matrix, and held-out test samples
- `POST /api/predict` — Body: `{"text": "..."}` -> Returns prediction (`REAL` / `FAKE`), confidence score, class probabilities, explanation, and top contributing TF-IDF n-grams
- `GET /api/history` — Retrieve saved detection history
- `DELETE /api/history/{id}` — Delete a single history record
- `DELETE /api/history` — Clear all history records
