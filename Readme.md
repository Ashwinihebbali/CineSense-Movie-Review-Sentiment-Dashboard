 # CineSense — Movie Review Sentiment Dashboard       
 
A Streamlit and scikit-learn sentiment analysis application for movie reviews, featuring live single-review scoring with word-level explainability, batch CSV analysis, vocabulary exploration, and session history tracking.
 
## Features 

- **Live Review Analyzer**
  - Five preset sample reviews (`Strong Positive`, `Strong Negative`, `Heartwarming Case`, `Negation Case`, `Mixed Review`) or custom text input.
  - Sentiment verdict card (`Positive`, `Negative`, or `Neutral / Insufficient Text`), probability split metrics, and vocabulary match coverage.
  - Interactive Plotly confidence gauge and polarity probability bar chart.
  - Inline green/red highlighting for positive and negative driver words (`feature_weights`), top-12 term impact bar chart, and token inspection (cleaned text, matched vocabulary terms, and out-of-vocabulary tokens).
- **Batch CSV Analyzer**
  - Downloadable sample CSV template (`sample_movie_reviews.csv`).
  - Upload any CSV file and select the column containing review text.
  - Summary KPIs, Sentiment Split donut chart, and Confidence Distribution histogram.
  - Filter scored rows by sentiment, minimum confidence threshold, and keyword search, then download the scored dataset (`movie_reviews_predictions.csv`).
- **Vocabulary & Review Explorer**
  - Catalog metrics (total reviews, positive/negative counts, active vocabulary size).
  - Top 15 Positive and Top 15 Negative sentiment driver words for the selected model.
  - Interactive **Word Polarity Lookup** to inspect learned weights for individual words or phrases.
  - Searchable and sentiment-filterable browser for `movie_reviews.csv`.
- **Session History**
  - Save analyzed reviews during a session, view a sentiment breakdown chart, export `review_history.csv`, or clear history.
- **Sidebar Controls**
  - Switch between trained models, adjust the low-confidence alert threshold (`0.50`–`0.90`, default `0.65`), toggle the low vocabulary overlap warning (`< 25%`), and retrain/refresh model artifacts directly from the UI.

## Models & Preprocessing

### Text Preprocessing (`src/preprocessing.py`)
`clean_text` prepares review text deterministically with no external NLTK download requirements:
1. Lowercases text and strips HTML tags, punctuation, and non-alphabetic characters.
2. Expands contractions (`can't` → `can not`, `won't` → `will not`, `shan't` → `shall not`, `n't` → ` not`) before punctuation removal.
3. Removes scikit-learn `ENGLISH_STOP_WORDS` while preserving negation terms (`no`, `not`, `nor`, `neither`, `never`, `none`, `nothing`, `nowhere`, `hardly`, `scarcely`, `barely`, `without`).
4. Applies lightweight plural normalization via `normalize_token`.

### Trained Models (`train_model.py`)
Training uses an 80/20 stratified train-test split (`random_state=42`) on `movie_reviews.csv` (`review`, `sentiment`) and exports three selectable pipelines into `models/model_bundle.joblib` (plus the primary pipeline in `models/sentiment_model.joblib`):
- **Default BoW + MultinomialNB** (`CountVectorizer` + `MultinomialNB`) — default active model
- **Bigram BoW (1,2) + MultinomialNB** (`CountVectorizer(ngram_range=(1, 2))` + `MultinomialNB`)
- **Bigram TF-IDF (1,2) + LogisticRegression** (`TfidfVectorizer(ngram_range=(1, 2))` + `LogisticRegression(max_iter=1000, random_state=42)`)

`train_model.py` also evaluates `BoW (max_features=500) + MultinomialNB` and `BoW (min_df=3) + MultinomialNB` in the printed comparison table.

## Project Structure

```text
.
├── app.py                        # Streamlit dashboard (CineSense)
├── train_model.py                # Model training, evaluation, and joblib export
├── movie_reviews.csv             # Labeled movie review dataset (review, sentiment)
├── movie reviews model.ipynb     # Exploratory/development notebook
├── BUILDING_PLAN.md              # Architecture and build notes
├── requirements.txt              # Python dependencies
├── models/
│   ├── sentiment_model.joblib    # Primary CountVectorizer + MultinomialNB pipeline
│   └── model_bundle.joblib       # Multi-model bundle, weights, and dataset summary
├── src/
│   ├── __init__.py
│   ├── preprocessing.py          # Text cleaning, contraction expansion, normalization
│   └── inference.py              # Model loading, single-review explainability, batch scoring
└── tests/
    └── test_pipeline.py          # Unit tests for preprocessing, artifacts, and inference
```

## Setup & Usage

### 1. Install Dependencies
```powershell
pip install -r requirements.txt
```
*(Or on Windows with Python 3.11: `py -3.11 -m pip install -r requirements.txt`)*

### 2. Train & Export Models (Optional)
Pre-trained artifacts are stored in `models/`, and `app.py` / `src/inference.py` will automatically run `train_and_export()` if `models/model_bundle.joblib` is missing. To retrain manually and print the model comparison table:
```powershell
python train_model.py
```

### 3. Launch the Streamlit Dashboard
```powershell
streamlit run app.py
```

### 4. Run Automated Tests
```powershell
python -m unittest discover -s tests -v
```

