"""Automated tests for preprocessing, model training, and inference."""

import unittest
import pandas as pd

from src.inference import load_model_bundle, predict_batch, predict_single
from src.preprocessing import clean_text
from train_model import BUNDLE_PATH, PRIMARY_MODEL_PATH


class SentimentPipelineTests(unittest.TestCase):
    """Verify preprocessing, serialized model artifacts, and prediction behavior."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.bundle = load_model_bundle()
        cls.default_model = cls.bundle["models"][cls.bundle["default_model_name"]]

    def test_clean_text_preserves_negation_and_strips_noise(self) -> None:
        raw = "<p>I can't recommend this 2026 movie — it was NOT good!</p>"
        cleaned = clean_text(raw)
        self.assertNotIn("<p>", cleaned)
        self.assertNotIn("2026", cleaned)
        self.assertIn("not", cleaned.split())
        self.assertNotIn("ca", cleaned.split())

    def test_artifacts_exist(self) -> None:
        self.assertTrue(PRIMARY_MODEL_PATH.exists())
        self.assertTrue(BUNDLE_PATH.exists())

    def test_default_model_accuracy(self) -> None:
        self.assertGreaterEqual(self.default_model["accuracy"], 0.99)

    def test_single_predictions(self) -> None:
        pos = predict_single("This movie was fantastic and I loved every scene.", self.default_model)
        neg = predict_single("The movie was extremely boring and disappointing.", self.default_model)
        tricky_pos = predict_single("A heartwarming story that made me smile the whole time.", self.default_model)
        negated = predict_single("Not good at all, I did not enjoy this movie.", self.default_model)
        empty = predict_single("12345 !!!", self.default_model)

        self.assertEqual(pos.sentiment, "Positive")
        self.assertEqual(neg.sentiment, "Negative")
        self.assertEqual(tricky_pos.sentiment, "Positive")
        self.assertEqual(negated.sentiment, "Negative")
        self.assertEqual(empty.sentiment, "Neutral / Insufficient Text")

    def test_batch_predictions(self) -> None:
        df = pd.DataFrame(
            {
                "review": [
                    "An absolute masterpiece with brilliant acting.",
                    "Terrible script and the direction was a mess.",
                ]
            }
        )
        out = predict_batch(df, "review", self.default_model)
        self.assertEqual(list(out["predicted_sentiment"]), ["Positive", "Negative"])
        self.assertIn("vocab_coverage", out.columns)
        self.assertIn("confidence", out.columns)


if __name__ == "__main__":
    unittest.main()

