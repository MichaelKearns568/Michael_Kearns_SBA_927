# SBA 927: Business Text Analytics Using NLP Techniques with Python

## Project Overview

This project applies Natural Language Processing (NLP) techniques using Python to process and analyze business and narrative text in `data/SBA927.txt` alongside sample support and review statements. It combines rule-based text preprocessing, Part-of-Speech (POS) tagging, and Named Entity Recognition (NER) in NLTK with sentiment analysis prompts/predictions via Hugging Face Transformers and contextual linguistic analysis via spaCy. Environment setup and dependency management are handled using `uv`.

## Key Concepts

* **Tokenization & Preprocessing:** Splitting text into tokens and cleaning noise, punctuation, and stop words prior to linguistic normalization and modeling.
* **Stemming vs. Lemmatization:** Reducing words via heuristic suffix stripping (stemming) versus dictionary- and context-aware morphological reduction (lemmatization).
* **Part-of-Speech (POS) Tagging:** Labeling tokens with grammatical categories (such as nouns, verbs, adjectives, and proper nouns) based on syntactic role.
* **Named Entity Recognition (NER):** Identifying and classifying key entities—such as people, organizations, locations, dates, and quantities—within unstructured text.
* **Sentiment Analysis & Pre-Trained Models:** Crafting structured sentiment prompts (`POSITIVE`, `NEGATIVE`, `NEUTRAL`) and evaluating pre-trained transformer and `spaCy` models against rule-based baselines.

## Project Structure

```text
michael_kearns_sba_927/
├── .gitignore
├── .python-version
├── README.md
├── pyproject.toml
├── uv.lock
├── data/
│   └── SBA927.txt
└── src/
    └── michael_kearns_sba_927/
        ├── __init__.py
        ├── pipeline.py
        └── llm_and_sentiment.py
```
# How to Set Up and Run This Project

## Prerequisites

* **Python:** `>=3.12`
* **Package Manager:** `uv`
* **Input File:** `data/SBA927.txt` in the project directory

## 1. Sync Dependencies

Install the project environment and dependencies from `pyproject.toml` and `uv.lock`:

    uv sync

## 2. Download Required Models and NLTK Data

Download the `spaCy` English model inside the `uv` environment:

    uv run -- spacy download en_core_web_sm

Download the NLTK datasets required for tokenization, POS tagging, lemmatization, and named entity recognition:

    uv run python -c "import nltk; nltk.download('punkt_tab'); nltk.download('stopwords'); nltk.download('averaged_perceptron_tagger_eng'); nltk.download('wordnet'); nltk.download('omw-1.4'); nltk.download('maxent_ne_chunker_tab'); nltk.download('words')"

## 3. Run the Scripts

Run the NLTK text analytics pipeline:

    uv run python src/michael_kearns_sba_927/pipeline.py

Run the sentiment analysis and `spaCy` comparison script (the first run downloads the Hugging Face sentiment model):

    uv run python src/michael_kearns_sba_927/llm_and_sentiment.py




