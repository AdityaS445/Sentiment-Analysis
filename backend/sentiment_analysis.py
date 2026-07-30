"""
Project 1 — Sentiment Analysis (Natural Language Processing)

Classifies a piece of text (e.g. a movie review) as Positive or Negative.

Pipeline
--------
Raw Text -> TF-IDF (numeric representation) -> Logistic Regression -> Prediction

TF-IDF ("Term Frequency - Inverse Document Frequency") scores a word highly
when it appears often in one document but rarely across the rest of the
corpus. This is what turns free-form text into the fixed-length numeric
vectors a classifier needs. The vectorizer is always *fit* on the training
split only, then used to *transform* the test split and any new text —
this simulates a deployed model meeting sentences it has never seen before.

This module has no Streamlit (or any UI) dependency, so it can be reused
from a script, a notebook, a test suite, or a web app.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Union

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split

# Resolved relative to this file, so it works regardless of the caller's
# current working directory (script, notebook, test runner, or Streamlit).
DATA_DIR = Path(__file__).resolve().parent.parent / "data"
DEFAULT_DATA_PATH = DATA_DIR / "sentiment_reviews.csv"


@dataclass
class SentimentPrediction:
    """Result of classifying a single piece of text."""

    label: str          # human-readable label, e.g. "Positive 😊"
    sentiment: int       # 1 = positive, 0 = negative
    confidence: float    # model's probability for the predicted class, 0-1


class SentimentAnalyzer:
    """TF-IDF + Logistic Regression sentiment classifier.

    Example
    -------
    >>> analyzer = SentimentAnalyzer()
    >>> analyzer.train()
    >>> analyzer.predict("I loved this movie").label
    'Positive 😊'
    """

    def __init__(
        self,
        data_path: Optional[Union[str, Path]] = None,
        random_state: int = 42,
    ):
        self.data_path = Path(data_path) if data_path else DEFAULT_DATA_PATH
        self.random_state = random_state

        self.vectorizer: Optional[TfidfVectorizer] = None
        self.model: Optional[LogisticRegression] = None
        self.metrics_: dict = {}

        self._df: Optional[pd.DataFrame] = None

    # ------------------------------------------------------------------ #
    # Data
    # ------------------------------------------------------------------ #
    def load_data(self) -> pd.DataFrame:
        """Loads the labeled review dataset from disk."""
        self._df = pd.read_csv(self.data_path)
        return self._df

    @property
    def data(self) -> pd.DataFrame:
        """The labeled dataset, loaded on first access."""
        if self._df is None:
            self.load_data()
        return self._df

    # ------------------------------------------------------------------ #
    # Training / evaluation
    # ------------------------------------------------------------------ #
    def train(self, test_size: float = 0.25) -> dict:
        """Splits the data, fits the vectorizer + model, and evaluates on the held-out test split.

        Returns a metrics dict containing accuracy, a full classification
        report, and a confusion matrix — everything a UI needs to display
        model performance without recomputing anything.
        """
        df = self.data
        X_text = df["review"]
        y = df["sentiment"]

        X_train_text, X_test_text, y_train, y_test = train_test_split(
            X_text,
            y,
            test_size=test_size,
            random_state=self.random_state,
            stratify=y,
        )

        self.vectorizer = TfidfVectorizer(lowercase=True, stop_words="english")
        X_train_tfidf = self.vectorizer.fit_transform(X_train_text)
        X_test_tfidf = self.vectorizer.transform(X_test_text)

        self.model = LogisticRegression(random_state=self.random_state)
        self.model.fit(X_train_tfidf, y_train)

        y_pred = self.model.predict(X_test_tfidf)

        self.metrics_ = {
            "accuracy": float(accuracy_score(y_test, y_pred)),
            "classification_report": classification_report(
                y_test, y_pred, zero_division=0, output_dict=True
            ),
            "confusion_matrix": confusion_matrix(y_test, y_pred).tolist(),
            "n_train": int(len(X_train_text)),
            "n_test": int(len(X_test_text)),
            "vocabulary_size": int(len(self.vectorizer.vocabulary_)),
        }
        return self.metrics_

    # ------------------------------------------------------------------ #
    # Inference
    # ------------------------------------------------------------------ #
    def predict(self, text: str) -> SentimentPrediction:
        """Classifies a single piece of text as Positive or Negative."""
        if self.model is None or self.vectorizer is None:
            raise RuntimeError(
                "The model has not been trained yet. Call `.train()` first."
            )
        if not text or not text.strip():
            raise ValueError("`text` must be a non-empty string.")

        vector = self.vectorizer.transform([text])
        prediction = int(self.model.predict(vector)[0])
        confidence = float(self.model.predict_proba(vector)[0].max())
        label = "Positive 😊" if prediction == 1 else "Negative 😞"

        return SentimentPrediction(
            label=label, sentiment=prediction, confidence=confidence
        )


if __name__ == "__main__":
    analyzer = SentimentAnalyzer()
    metrics = analyzer.train()

    print(f"Trained on {metrics['n_train']} reviews, tested on {metrics['n_test']}.")
    print(f"Accuracy: {metrics['accuracy']:.2%}")
    print(f"Vocabulary size: {metrics['vocabulary_size']} words\n")

    sample_reviews = [
        "The movie was absolutely fantastic",
        "This was boring and disappointing",
        "I loved the acting and the story",
    ]
    for review in sample_reviews:
        result = analyzer.predict(review)
        print(f"{review!r:55s} -> {result.label:12s} ({result.confidence:.1%} confident)")
