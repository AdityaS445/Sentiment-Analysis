import pytest

from backend.sentiment_analysis import SentimentAnalyzer, SentimentPrediction


@pytest.fixture(scope="module")
def trained_analyzer() -> SentimentAnalyzer:
    analyzer = SentimentAnalyzer()
    analyzer.train()
    return analyzer


def test_dataset_loads_and_is_balanced():
    analyzer = SentimentAnalyzer()
    df = analyzer.load_data()
    assert len(df) == 232
    assert set(df["sentiment"].unique()) == {0, 1}
    assert df["sentiment"].value_counts().to_dict() == {0: 116, 1: 116}
    assert df["review"].isnull().sum() == 0


def test_train_returns_metrics(trained_analyzer: SentimentAnalyzer):
    metrics = trained_analyzer.metrics_
    assert 0.0 <= metrics["accuracy"] <= 1.0
    assert metrics["n_train"] + metrics["n_test"] == 232
    assert "classification_report" in metrics
    assert len(metrics["confusion_matrix"]) == 2  # 2x2 matrix for binary classification


def test_train_is_reasonably_accurate(trained_analyzer: SentimentAnalyzer):
    # This is a small, clean synthetic dataset — a working pipeline should
    # comfortably clear a high bar. A low score here would flag a real bug.
    assert trained_analyzer.metrics_["accuracy"] >= 0.85


@pytest.mark.parametrize(
    "text,expected_sentiment",
    [
        ("The movie was absolutely fantastic and brilliant", 1),
        ("This was boring and disappointing and dreadful", 0),
        ("I loved the wonderful acting and beautiful story", 1),
        ("What a terrible awful horrible experience", 0),
    ],
)
def test_predict_obvious_cases(trained_analyzer, text, expected_sentiment):
    result = trained_analyzer.predict(text)
    assert isinstance(result, SentimentPrediction)
    assert result.sentiment == expected_sentiment
    assert 0.0 <= result.confidence <= 1.0


def test_predict_before_train_raises():
    analyzer = SentimentAnalyzer()
    with pytest.raises(RuntimeError):
        analyzer.predict("Doesn't matter, model isn't trained")


def test_predict_empty_text_raises(trained_analyzer):
    with pytest.raises(ValueError):
        trained_analyzer.predict("")
    with pytest.raises(ValueError):
        trained_analyzer.predict("   ")


def test_predict_is_deterministic(trained_analyzer):
    a = trained_analyzer.predict("A truly wonderful film")
    b = trained_analyzer.predict("A truly wonderful film")
    assert a.sentiment == b.sentiment
    assert a.confidence == b.confidence
