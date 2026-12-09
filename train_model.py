"""Train, evaluate, and export movie review sentiment models from movie_reviews.csv."""

from pathlib import Path
from typing import Any, Dict, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

from src.preprocessing import clean_text

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "movie_reviews.csv"
MODELS_DIR = BASE_DIR / "models"
PRIMARY_MODEL_PATH = MODELS_DIR / "sentiment_model.joblib"
BUNDLE_PATH = MODELS_DIR / "model_bundle.joblib"


def _compute_feature_weights(pipeline: Pipeline) -> Dict[str, float]:
    """Map vocabulary terms to signed log-odds/weights (+ means Positive, - means Negative)."""
    vectorizer = pipeline.named_steps["vectorizer"]
    classifier = pipeline.named_steps["classifier"]
    feature_names = vectorizer.get_feature_names_out()
    classes = list(classifier.classes_)
    pos_idx = classes.index("Positive")
    neg_idx = classes.index("Negative")

    if hasattr(classifier, "feature_log_prob_"):
        weights = classifier.feature_log_prob_[pos_idx] - classifier.feature_log_prob_[neg_idx]
    elif hasattr(classifier, "coef_"):
        coef = classifier.coef_[0]
        # coef_[0] corresponds to classes_[1]
        weights = coef if pos_idx == 1 else -coef
    else:
        weights = np.zeros(len(feature_names))

    return {term: float(w) for term, w in zip(feature_names, weights)}


def _evaluate_pipeline(
    name: str,
    description: str,
    pipeline: Pipeline,
    X_train: pd.Series,
    X_test: pd.Series,
    y_train: pd.Series,
    y_test: pd.Series,
) -> Dict[str, Any]:
    """Fit a pipeline, evaluate on the test split, and extract interpretability metadata."""
    pipeline.fit(X_train, y_train)
    y_pred = pipeline.predict(X_test)
    feature_weights = _compute_feature_weights(pipeline)
    sorted_weights = sorted(feature_weights.items(), key=lambda x: x[1], reverse=True)

    return {
        "name": name,
        "description": description,
        "pipeline": pipeline,
        "vocab_size": len(pipeline.named_steps["vectorizer"].get_feature_names_out()),
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "precision": float(precision_score(y_test, y_pred, pos_label="Positive")),
        "recall": float(recall_score(y_test, y_pred, pos_label="Positive")),
        "f1_score": float(f1_score(y_test, y_pred, pos_label="Positive")),
        "confusion_matrix": confusion_matrix(y_test, y_pred, labels=["Positive", "Negative"]).tolist(),
        "classification_report": classification_report(y_test, y_pred, output_dict=True),
        "feature_weights": feature_weights,
        "top_positive_features": sorted_weights[:15],
        "top_negative_features": list(reversed(sorted_weights[-15:])),
    }


def train_and_export(data_path: Path = DATA_PATH, models_dir: Path = MODELS_DIR) -> Tuple[Path, Path]:
    """Train the primary notebook model and comparison models, then save artifacts."""
    df = pd.read_csv(data_path)
    df = df.dropna(subset=["review", "sentiment"]).copy()
    df["clean_review"] = df["review"].apply(clean_text)

    X_train, X_test, y_train, y_test = train_test_split(
        df["clean_review"],
        df["sentiment"],
        test_size=0.2,
        random_state=42,
        stratify=df["sentiment"],
    )

    model_specs = [
        (
            "Default BoW + MultinomialNB",
            "Trained Bag-of-Words unigram CountVectorizer + Multinomial Naive Bayes (from notebook).",
            Pipeline(
                [
                    ("vectorizer", CountVectorizer()),
                    ("classifier", MultinomialNB()),
                ]
            ),
        ),
        (
            "Bigram BoW (1,2) + MultinomialNB",
            "Bag-of-Words with unigrams & bigrams to capture negation phrases like 'not good'.",
            Pipeline(
                [
                    ("vectorizer", CountVectorizer(ngram_range=(1, 2))),
                    ("classifier", MultinomialNB()),
                ]
            ),
        ),
        (
            "Bigram TF-IDF (1,2) + LogisticRegression",
            "TF-IDF weighted unigrams & bigrams with Logistic Regression for calibrated probabilities.",
            Pipeline(
                [
                    ("vectorizer", TfidfVectorizer(ngram_range=(1, 2))),
                    ("classifier", LogisticRegression(max_iter=1000, random_state=42)),
                ]
            ),
        ),
    ]

    trained_models: Dict[str, Dict[str, Any]] = {}
    for name, desc, pipe in model_specs:
        trained_models[name] = _evaluate_pipeline(name, desc, pipe, X_train, X_test, y_train, y_test)

    # Extra notebook Task 9 comparison rows (max_features=500, min_df=3)
    comparison_rows = []
    for name, info in trained_models.items():
        comparison_rows.append(
            {
                "Configuration": name,
                "Vocabulary Size": info["vocab_size"],
                "Accuracy": info["accuracy"],
                "Precision": info["precision"],
                "Recall": info["recall"],
                "F1 Score": info["f1_score"],
            }
        )

    for extra_name, vec in [
        ("BoW (max_features=500) + MultinomialNB", CountVectorizer(max_features=500)),
        ("BoW (min_df=3) + MultinomialNB", CountVectorizer(min_df=3)),
    ]:
        extra_pipe = Pipeline([("vectorizer", vec), ("classifier", MultinomialNB())])
        extra_info = _evaluate_pipeline(extra_name, extra_name, extra_pipe, X_train, X_test, y_train, y_test)
        comparison_rows.append(
            {
                "Configuration": extra_name,
                "Vocabulary Size": extra_info["vocab_size"],
                "Accuracy": extra_info["accuracy"],
                "Precision": extra_info["precision"],
                "Recall": extra_info["recall"],
                "F1 Score": extra_info["f1_score"],
            }
        )

    # Dataset exploration summaries for the Streamlit insights tab
    pos_words = " ".join(df[df["sentiment"] == "Positive"]["clean_review"]).split()
    neg_words = " ".join(df[df["sentiment"] == "Negative"]["clean_review"]).split()
    pos_top = pd.Series(pos_words).value_counts().head(15).reset_index()
    pos_top.columns = ["word", "count"]
    neg_top = pd.Series(neg_words).value_counts().head(15).reset_index()
    neg_top.columns = ["word", "count"]

    models_dir.mkdir(parents=True, exist_ok=True)
    primary_pipeline = trained_models["Default BoW + MultinomialNB"]["pipeline"]
    joblib.dump(primary_pipeline, models_dir / PRIMARY_MODEL_PATH.name)

    bundle = {
        "default_model_name": "Default BoW + MultinomialNB",
        "models": trained_models,
        "comparison_table": pd.DataFrame(comparison_rows),
        "dataset_summary": {
            "total_rows": int(len(df)),
            "train_size": int(len(X_train)),
            "test_size": int(len(X_test)),
            "class_counts": df["sentiment"].value_counts().to_dict(),
            "avg_word_count": float(df["review"].str.split().str.len().mean()),
            "pos_top_words": pos_top,
            "neg_top_words": neg_top,
        },
    }
    joblib.dump(bundle, models_dir / BUNDLE_PATH.name)
    return models_dir / PRIMARY_MODEL_PATH.name, models_dir / BUNDLE_PATH.name


if __name__ == "__main__":
    primary_path, bundle_path = train_and_export()
    bundle = joblib.load(bundle_path)
    print(f"Saved primary model: {primary_path}")
    print(f"Saved model bundle:  {bundle_path}")
    print("\nModel Comparison:")
    print(bundle["comparison_table"].to_string(index=False))

