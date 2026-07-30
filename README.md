# 😊 Sentiment Analysis

[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/built%20with-Streamlit-ff4b4b)](https://streamlit.io/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)
[![Tests](https://github.com/<your-username>/<your-repo-name>/actions/workflows/tests.yml/badge.svg)](https://github.com/<your-username>/<your-repo-name>/actions/workflows/tests.yml)

A small NLP app that classifies text — like a movie review — as **positive** or **negative**, built with TF-IDF and Logistic Regression, deployed with Streamlit.

**🚀 Live demo:** `https://<your-app-name>.streamlit.app` — replace this link once you've deployed (see [Deploying to Streamlit Community Cloud](#deploying-to-streamlit-community-cloud) below).

`Raw Text → TF-IDF → Logistic Regression → Positive / Negative`

> This is one of four standalone AI mini-projects in a small portfolio series (NLP, computer vision × 2, recommendation systems). This repo is fully self-contained — no need for the other three.

---

## How it works

Trained on 232 hand-labeled movie reviews (116 positive, 116 negative):

1. **TF-IDF** (Term Frequency – Inverse Document Frequency) converts each review into a vector of numbers. A word scores highly if it appears often in *this* review but rarely across the rest — common words like "the" get a low weight, distinctive words like "brilliant" get a high one.
2. The vectorizer is **fit only on the training data**, then used to *transform* the test data and any new text — a deployed model always meets sentences it has never seen, so evaluation mirrors that.
3. **Logistic Regression** learns a boundary that best separates the numeric patterns of positive reviews from negative ones.
4. At prediction time, the model also reports a **confidence score** — the probability it assigns to the predicted class.

The app shows live predictions, a full classification report, a confusion matrix, and the underlying dataset.

## Project structure

```
sentiment-analysis-app/
├── app.py                       # Streamlit entry point
├── ui_helpers.py                # Small shared UI styling helpers
├── backend/
│   ├── __init__.py
│   └── sentiment_analysis.py    # All the actual ML logic — no Streamlit import
├── data/
│   └── sentiment_reviews.csv    # 232 labeled movie reviews
├── tests/
│   ├── conftest.py
│   └── test_sentiment_analysis.py
├── notebooks/
│   └── AI_Playground_4_Real_World_AI_Projects_v4.ipynb   # original exploratory notebook
├── .github/workflows/tests.yml  # CI: runs pytest on every push/PR
├── .streamlit/config.toml       # theme + server settings
├── requirements.txt
├── pyproject.toml               # pytest config + project metadata
├── .gitignore
├── LICENSE
└── README.md
```

`backend/sentiment_analysis.py` has **zero Streamlit imports** — it's a plain, reusable Python class you could drop into a script, notebook, or a different UI entirely. `app.py` is a thin layer that calls into it.

## Quickstart (run locally)

```bash
# 1. Clone your repo (after you've pushed it — see below) and enter it
git clone https://github.com/<your-username>/<your-repo-name>.git
cd <your-repo-name>

# 2. Create and activate a virtual environment
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Run the app
streamlit run app.py
```

The app opens at `http://localhost:8501`.

You can also run the backend directly, with no Streamlit involved at all:

```bash
python backend/sentiment_analysis.py
```

## Running the tests

```bash
pytest
```

A GitHub Actions workflow (`.github/workflows/tests.yml`) runs this same suite automatically on every push and pull request once this repo is on GitHub — no setup required.

## Deploying to Streamlit Community Cloud

1. Push this repo to GitHub (see the next section if you haven't yet).
2. Go to **[share.streamlit.io](https://share.streamlit.io)** and sign in with GitHub.
3. Click **"New app"**, then choose:
   - **Repository:** `<your-username>/<your-repo-name>`
   - **Branch:** `main`
   - **Main file path:** `app.py`
4. Open **"Advanced settings"** and set the **Python version** to **3.11**.
5. Click **Deploy**.

## Pushing this repo to GitHub

If this folder isn't a git repo yet:

```bash
cd sentiment-analysis-app
git init
git add .
git commit -m "Initial commit: Sentiment Analysis app"
git branch -M main
git remote add origin https://github.com/<your-username>/<your-repo-name>.git
git push -u origin main
```

(Create the empty repository on GitHub first via **New repository** — don't initialize it with a README there, to avoid a merge conflict with this one.)

## Design notes

- **Backend has zero Streamlit imports** and is independently unit-tested.
- The TF-IDF vectorizer is fit **only** on the training split, matching how a real deployed model would behave when it meets new text.
- This model only recognizes exact words it saw during training — no synonym understanding, no sarcasm detection. A production system would train on far more data or use a model that understands word meaning rather than exact word matches.

## Credits

Built from an original teaching notebook (`notebooks/AI_Playground_4_Real_World_AI_Projects_v4.ipynb`), refactored here into a tested package with a deployable Streamlit front end.

## License

[MIT](LICENSE) — update the copyright name in `LICENSE` before publishing.
