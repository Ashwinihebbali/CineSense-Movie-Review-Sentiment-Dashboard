# Building Plan — Movie Review Sentiment Streamlit App

## 1. Required Files
- `movie_reviews.csv`: Labeled movie review dataset (`review`, `sentiment`).
- `src/preprocessing.py`: Offline text cleaning (`clean_text`, `normalize_token`, `tokenize_cleaned`) with contraction expansion (`can't` -> `can not`, `won't` -> `will not`, `n't` -> `not`) and negation preservation (`not`, `no`, `nor`, `neither`, `never`).
- `train_model.py`: Builds and persists the trained scikit-learn pipelines to `models/sentiment_model.joblib` and `models/model_bundle.joblib`.
- `src/inference.py`: Loads cached model artifacts (`load_model_bundle`), runs single-review prediction with term weights and vocabulary coverage (`predict_single`), and scores batch DataFrames (`predict_batch`).
- `app.py`: Streamlit dashboard (`Live Review Analyzer`, `Batch CSV Analyzer`, `Vocabulary & Review Explorer`, `History`).
- `tests/test_pipeline.py`: Automated tests for preprocessing, model artifacts, and single/batch inference.
- `requirements.txt`: Required Python dependencies (`streamlit`, `pandas`, `numpy`, `scikit-learn`, `joblib`, `plotly`).

---

## 2. Build Steps

### Step 1 — Environment Setup
```powershell
py -3.11 -m pip install -r requirements.txt
```

### Step 2 — Text Preprocessing (`src/preprocessing.py`)
1. Lowercase text and strip HTML tags, punctuation, and non-alphabetic characters.
2. Expand contractions before punctuation removal so negations are retained.
3. Filter English stopwords while preserving negation words.
4. Apply lightweight plural normalization (`normalize_token`) with no external NLTK download dependency.

### Step 3 — Model Serialization (`train_model.py`)
1. Clean `movie_reviews.csv` reviews using `clean_text`.
2. Fit scikit-learn pipelines and compute per-term sentiment weights:
   - `Default BoW + MultinomialNB` (`CountVectorizer` + `MultinomialNB`)
   - `Bigram BoW (1,2) + MultinomialNB` (`CountVectorizer(ngram_range=(1, 2))` + `MultinomialNB`)
   - `Bigram TF-IDF (1,2) + LogisticRegression` (`TfidfVectorizer(ngram_range=(1, 2))` + `LogisticRegression`)
3. Export `models/sentiment_model.joblib` and `models/model_bundle.joblib`.

```powershell
py -3.11 train_model.py
```

### Step 4 — Inference & Explainability (`src/inference.py`)
1. Load `models/model_bundle.joblib` (auto-training if missing).
2. Return predicted sentiment, class probabilities, vocabulary match ratio, matched/unmatched tokens, and per-term impact scores for single reviews.
3. Vectorize and score uploaded CSV columns in batch (`predict_batch`).

### Step 5 — Streamlit Dashboard (`app.py`)
1. **Sidebar**: Model selector, vocabulary size, confidence alert threshold, OOV warning toggle, session counter, and model refresh button.
2. **Live Review Analyzer**: Preset sample buttons, verdict card, Plotly confidence gauge & polarity split chart, inline green/red word highlighting, word impact chart, and token inspection.
3. **Batch CSV Analyzer**: Sample CSV template download, CSV upload, sentiment split donut chart, confidence histogram, keyword/confidence filters, and scored CSV download.
4. **Vocabulary & Review Explorer**: Catalog counts, top 15 Positive/Negative driver words, word polarity lookup, and searchable review browser.
5. **History**: Session analysis summary, sentiment breakdown chart, CSV export, and clear action.

### Step 6 — Verification & Launch
```powershell
py -3.11 -m unittest discover -s tests -v
py -3.11 -m streamlit run app.py
```
