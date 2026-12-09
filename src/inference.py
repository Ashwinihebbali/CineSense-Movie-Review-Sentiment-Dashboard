"""Inference and explainability helpers for the serialized sentiment models."""

from dataclasses import dataclass
from typing import Any, Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd

from src.preprocessing import clean_text, tokenize_cleaned
from train_model import BUNDLE_PATH, train_and_export


@dataclass
class PredictionResult:
    """Structured prediction output for a single movie review."""

    raw_text: str
    cleaned_text: str
    sentiment: str
    confidence: float
    pos_probability: float
    neg_probability: float
    matched_terms: List[str]
    oov_tokens: List[str]
    vocab_coverage: float
    term_contributions: List[Tuple[str, float]]


def load_model_bundle() -> Dict[str, Any]:
    """Load the persisted model bundle, training first if missing."""
    if not BUNDLE_PATH.exists():
        train_and_export()
    return joblib.load(BUNDLE_PATH)


def predict_single(review_text: str, model_entry: Dict[str, Any]) -> PredictionResult:
    """Predict sentiment and token-level contributions for a single review."""
    pipeline = model_entry["pipeline"]
    vectorizer = pipeline.named_steps["vectorizer"]
    classifier = pipeline.named_steps["classifier"]
    feature_weights: Dict[str, float] = model_entry["feature_weights"]

    cleaned = clean_text(review_text)
    tokens = tokenize_cleaned(review_text)

    if not cleaned:
        return PredictionResult(
            raw_text=review_text,
            cleaned_text="",
            sentiment="Neutral / Insufficient Text",
            confidence=0.5,
            pos_probability=0.5,
            neg_probability=0.5,
            matched_terms=[],
            oov_tokens=[],
            vocab_coverage=0.0,
            term_contributions=[],
        )

    vector = vectorizer.transform([cleaned])
    probs = classifier.predict_proba(vector)[0]
    classes = list(classifier.classes_)
    pos_prob = float(probs[classes.index("Positive")])
    neg_prob = float(probs[classes.index("Negative")])
    sentiment = "Positive" if pos_prob >= neg_prob else "Negative"
    confidence = max(pos_prob, neg_prob)

    vocab = vectorizer.vocabulary_
    feature_names = vectorizer.get_feature_names_out()
    nonzero_cols = vector.nonzero()[1]

    matched_terms: List[str] = []
    contributions: List[Tuple[str, float]] = []
    for col_idx in nonzero_cols:
        term = str(feature_names[col_idx])
        matched_terms.append(term)
        # Weight scaled by transformed feature value (count or TF-IDF weight)
        val = float(vector[0, col_idx])
        weight = feature_weights.get(term, 0.0) * val
        contributions.append((term, weight))

    contributions.sort(key=lambda item: abs(item[1]), reverse=True)

    unigram_oov = [tok for tok in tokens if tok not in vocab]
    coverage = (len(tokens) - len(unigram_oov)) / len(tokens) if tokens else 0.0

    return PredictionResult(
        raw_text=review_text,
        cleaned_text=cleaned,
        sentiment=sentiment,
        confidence=confidence,
        pos_probability=pos_prob,
        neg_probability=neg_prob,
        matched_terms=matched_terms,
        oov_tokens=unigram_oov,
        vocab_coverage=coverage,
        term_contributions=contributions,
    )


def predict_batch(df: pd.DataFrame, text_column: str, model_entry: Dict[str, Any]) -> pd.DataFrame:
    """Run batch sentiment predictions on a DataFrame column."""
    pipeline = model_entry["pipeline"]
    vectorizer = pipeline.named_steps["vectorizer"]
    classifier = pipeline.named_steps["classifier"]
    classes = list(classifier.classes_)
    pos_idx = classes.index("Positive")
    neg_idx = classes.index("Negative")

    raw_series = df[text_column].fillna("").astype(str)
    cleaned_series = raw_series.apply(clean_text)

    matrix = vectorizer.transform(cleaned_series)
    probs = classifier.predict_proba(matrix)
    pos_probs = probs[:, pos_idx]
    neg_probs = probs[:, neg_idx]

    preds = np.where(pos_probs >= neg_probs, "Positive", "Negative")
    confidences = np.maximum(pos_probs, neg_probs)

    vocab = vectorizer.vocabulary_
    coverages = []
    for cleaned in cleaned_series:
        toks = cleaned.split()
        if not toks:
            coverages.append(0.0)
        else:
            matched = sum(1 for t in toks if t in vocab)
            coverages.append(matched / len(toks))

    result_df = df.copy()
    result_df["predicted_sentiment"] = np.where(cleaned_series == "", "Insufficient Text", preds)
    result_df["confidence"] = np.where(cleaned_series == "", 0.5, confidences).round(4)
    result_df["positive_prob"] = np.where(cleaned_series == "", 0.5, pos_probs).round(4)
    result_df["negative_prob"] = np.where(cleaned_series == "", 0.5, neg_probs).round(4)
    result_df["vocab_coverage"] = np.round(coverages, 4)
    return result_df

