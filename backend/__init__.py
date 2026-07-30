"""
Sentiment Analysis — backend package.

Framework-agnostic core logic (no Streamlit import here). `app.py` at the
project root is the thin UI layer that calls into this package.
"""

from .sentiment_analysis import SentimentAnalyzer, SentimentPrediction

__all__ = ["SentimentAnalyzer", "SentimentPrediction"]

__version__ = "1.0.0"
