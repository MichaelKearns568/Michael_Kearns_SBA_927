from pathlib import Path
import spacy
from transformers import pipeline


def load_sample_texts(limit_from_file: int = 3) -> list[str]:
    """Load sample business/review texts plus optional lines from data/SBA927.txt."""
    data_path = Path("data/SBA927.txt")
    file_lines: list[str] = []
    if data_path.exists():
        file_lines = [
            line.strip()
            for line in data_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]

    business_and_review_samples = [
        "The new automated support assistant resolved my issue in seconds and saved our team hours.",
        "The system update broke our reporting export and customer support has not replied.",
        "The quarterly release notes list three minor bug fixes and a scheduled maintenance window.",
    ]

    return business_and_review_samples + file_lines[:limit_from_file]


def build_sentiment_prompts(texts: list[str]) -> list[str]:
    """Create structured prompts for classifying positive, negative, or neutral sentiment."""
    prompts: list[str] = []
    for idx, text in enumerate(texts, start=1):
        prompt = (
            f"Prompt {idx}:\n"
            "Classify the sentiment of the following text as POSITIVE, NEGATIVE, or NEUTRAL, "
            "and provide a brief explanation.\n"
            f'Text: "{text}"'
        )
        prompts.append(prompt)
    return prompts


def run_sentiment_analysis(texts: list[str]) -> None:
    """Display sentiment prompts and run a pre-trained sentiment pipeline."""
    prompts = build_sentiment_prompts(texts)
    sentiment_clf = pipeline("sentiment-analysis")

    print("=== SENTIMENT ANALYSIS PROMPTS ===")
    for prompt in prompts:
        print(prompt)
        print("-" * 50)

    print("\n=== SENTIMENT ANALYSIS RESULTS ===")
    predictions = sentiment_clf(texts)
    for idx, (text, pred) in enumerate(zip(texts, predictions), start=1):
        print(f"Text {idx}: {text}")
        print(f"Prediction: {pred['label']} (score: {pred['score']:.4f})\n")


def run_pretrained_model_comparison(texts: list[str]) -> None:
    """Run spaCy en_core_web_sm for tokenization, POS tagging, lemmatization, and NER."""
    nlp = spacy.load("en_core_web_sm")

    print("=== PRE-TRAINED MODEL (spaCy en_core_web_sm) RESULTS ===")
    for idx, text in enumerate(texts, start=1):
        doc = nlp(text)
        tokens_pos_lemma = [(token.text, token.pos_, token.lemma_)
                            for token in doc]
        entities = [(ent.text, ent.label_) for ent in doc.ents]

        print(f"Text {idx}: {text}")
        print(f"Token / POS / Lemma: {tokens_pos_lemma}")
        print(f"Named Entities: {entities}\n")


if __name__ == "__main__":
    samples = load_sample_texts(limit_from_file=3)
    run_sentiment_analysis(samples)
    run_pretrained_model_comparison(samples)
