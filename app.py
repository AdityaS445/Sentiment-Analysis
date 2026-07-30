"""
Sentiment Analysis — standalone Streamlit app.

Run with:  streamlit run app.py

Thin UI layer only. All the actual ML logic lives in
`backend/sentiment_analysis.py` and has its own unit tests in `tests/`.
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import streamlit as st

ROOT_DIR = Path(__file__).resolve().parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from backend.sentiment_analysis import SentimentAnalyzer  # noqa: E402
from ui_helpers import inject_base_styles, render_header  # noqa: E402

st.set_page_config(page_title="Sentiment Analysis", page_icon="😊", layout="wide")
inject_base_styles()

render_header(
    icon="😊",
    title="Sentiment Analysis",
    eyebrow="Natural Language Processing",
    subtitle="Decide whether a piece of text expresses a positive or negative opinion.",
)


@st.cache_resource(show_spinner="Training the TF-IDF + Logistic Regression model...")
def get_trained_analyzer() -> SentimentAnalyzer:
    analyzer = SentimentAnalyzer()
    analyzer.train()
    return analyzer


analyzer = get_trained_analyzer()
metrics = analyzer.metrics_

m1, m2, m3, m4 = st.columns(4)
m1.metric("Test accuracy", f"{metrics['accuracy']:.1%}")
m2.metric("Training reviews", metrics["n_train"])
m3.metric("Held-out test reviews", metrics["n_test"])
m4.metric("Vocabulary size", f"{metrics['vocabulary_size']} words")

tab_try, tab_performance, tab_data, tab_how = st.tabs(
    ["🔮 Try it", "📊 Model performance", "🗂️ Dataset", "🧠 How it works"]
)

# --------------------------------------------------------------------- #
# Try it
# --------------------------------------------------------------------- #
with tab_try:
    if "sentiment_input" not in st.session_state:
        st.session_state.sentiment_input = "I thought the movie was exciting and wonderful"

    def _set_example(text: str) -> None:
        st.session_state.sentiment_input = text

    st.text_area("Type a movie review:", key="sentiment_input", height=100)

    st.caption("Or try an example:")
    examples = [
        "The acting was brilliant and the story was captivating",
        "This was a complete waste of time and money",
        "The visuals were stunning but the plot felt flat",
    ]
    ex_cols = st.columns(3)
    for col, example in zip(ex_cols, examples):
        col.button(example, use_container_width=True, on_click=_set_example, args=(example,))

    analyze_clicked = st.button("Analyze Sentiment", type="primary")

    if analyze_clicked:
        text = st.session_state.sentiment_input
        if not text.strip():
            st.warning("Type a review first.")
        else:
            result = analyzer.predict(text)
            col_result, col_conf = st.columns([2, 1])
            with col_result:
                if result.sentiment == 1:
                    st.success(f"### {result.label}")
                else:
                    st.error(f"### {result.label}")
            with col_conf:
                st.metric("Confidence", f"{result.confidence:.1%}")
                st.progress(result.confidence)

    with st.expander("Why might a confident prediction still be wrong?"):
        st.markdown(
            """
This model only recognizes **exact words** it saw during training — it has
no understanding of synonyms, sarcasm, or mixed sentiment (*"the acting was
great but the story was a mess"*). A production system would train on far
more data, or use a model that understands word meaning rather than exact
word matches.
            """
        )

# --------------------------------------------------------------------- #
# Model performance
# --------------------------------------------------------------------- #
with tab_performance:
    col_report, col_matrix = st.columns([3, 2])

    with col_report:
        st.markdown("#### Classification report")
        report_dict = metrics["classification_report"]
        report_rows = {k: v for k, v in report_dict.items() if isinstance(v, dict)}
        report_df = pd.DataFrame(report_rows).transpose().rename(
            index={"0": "Negative", "1": "Positive"}
        )
        st.dataframe(report_df.round(3), use_container_width=True)
        st.caption(
            "**Precision** — of everything labeled positive, how much actually was. "
            "**Recall** — of everything that actually was positive, how much was found. "
            "**F1-score** — the balance between the two."
        )

    with col_matrix:
        st.markdown("#### Confusion matrix")
        fig, ax = plt.subplots(figsize=(4, 3.3))
        sns.heatmap(
            metrics["confusion_matrix"],
            annot=True,
            fmt="d",
            cmap="Blues",
            xticklabels=["Negative", "Positive"],
            yticklabels=["Negative", "Positive"],
            cbar=False,
            ax=ax,
        )
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
        fig.tight_layout()
        st.pyplot(fig, use_container_width=True)

# --------------------------------------------------------------------- #
# Dataset
# --------------------------------------------------------------------- #
with tab_data:
    st.markdown(f"#### {len(analyzer.data)} labeled reviews")
    st.bar_chart(analyzer.data["sentiment"].map({0: "Negative", 1: "Positive"}).value_counts())
    st.dataframe(analyzer.data, use_container_width=True, height=350)

# --------------------------------------------------------------------- #
# How it works
# --------------------------------------------------------------------- #
with tab_how:
    st.markdown(
        """
**Pipeline:** `Raw Text → TF-IDF (numbers) → Logistic Regression → Prediction`

1. **TF-IDF** (Term Frequency – Inverse Document Frequency) converts each
   review into a vector of numbers. A word scores highly if it appears
   often in *this* review but rarely across the rest — common words like
   "the" get a low weight, distinctive words like "brilliant" get a high one.
2. The vectorizer is **fit only on the training data**, then used to
   *transform* the test data and any new text — a deployed model always
   meets sentences it has never seen, so evaluation mirrors that.
3. **Logistic Regression** learns a boundary that best separates the
   numeric patterns of positive reviews from negative ones.
4. At prediction time, the model also reports its **confidence** — the
   probability it assigns to the predicted class.
        """
    )

st.divider()
st.caption("Built with TF-IDF + Logistic Regression (scikit-learn) and Streamlit.")
