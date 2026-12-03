from pathlib import Path
import spacy
from transformers import pipeline

MODEL_ID = "distilbert-base-uncased-finetuned-sst-2-english"
SPACY_MODEL = "en_core_web_sm"

# Supplemental business/support test cases (distinct from the required SBA 927 / I, Robot dataset)
SUPPLEMENTAL_BUSINESS_SAMPLES: list[tuple[str, str]] = [
    (
        "The new automated support assistant resolved my issue in seconds and saved our team hours.",
        "POSITIVE",
    ),
    (
        "The system update broke our reporting export and customer support has not replied.",
        "NEGATIVE",
    ),
    (
        "The quarterly release notes list three minor bug fixes and a scheduled maintenance window.",
        "NEUTRAL",
    ),
]


def resolve_data_path() -> Path:
    repo_root_candidate = Path(__file__).resolve(
    ).parents[2] / "data" / "SBA927.txt"
    cwd_candidate = Path("data") / "SBA927.txt"
    return repo_root_candidate if repo_root_candidate.exists() else cwd_candidate


def load_dataset_texts(limit: int | None = None) -> list[str]:
    """Load lines from the SBA 927 (I, Robot) dataset."""
    data_path = resolve_data_path()
    if not data_path.exists():
        return []
    lines = [
        line.strip()
        for line in data_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    return lines[:limit] if limit is not None else lines


def build_few_shot_sentiment_prompt(target_text: str) -> str:
    """Build a three-class (POSITIVE, NEGATIVE, NEUTRAL) prompt with labeled examples."""
    return (
        "Classify the sentiment of the target text as POSITIVE, NEGATIVE, or NEUTRAL.\n"
        "Examples:\n"
        '- Text: "The onboarding guide made setup quick and clear." -> Label: POSITIVE\n'
        '- Text: "Invoices failed to sync after the billing patch." -> Label: NEGATIVE\n'
        '- Text: "Support hours are Monday through Friday from 9 AM to 5 PM." -> Label: NEUTRAL\n'
        f'- Text: "{target_text}" -> Label:'
    )


def run_sentiment_analysis(labeled_texts: list[tuple[str, str | None]]) -> None:
    """Display structured prompts and evaluate pre-trained DistilBERT SST-2 predictions."""
    texts = [text for text, _ in labeled_texts]
    reference_labels = [ref for _, ref in labeled_texts]

    print("=== SENTIMENT ANALYSIS PROMPTS (SAMPLE) ===")
    if texts:
        print(build_few_shot_sentiment_prompt(texts[0]))
        print("-" * 50)

    print(
        f"\n=== SENTIMENT ANALYSIS RESULTS (Model: {MODEL_ID} | Binary: POSITIVE/NEGATIVE) ===")
    sentiment_clf = pipeline("sentiment-analysis", model=MODEL_ID)
    predictions = sentiment_clf(texts)

    evaluated_count = 0
    matched_count = 0

    for idx, (text, ref_label, pred) in enumerate(
        zip(texts, reference_labels, predictions), start=1
    ):
        pred_label = pred["label"]
        score = pred["score"]
        print(f"Text {idx}: {text}")
        print(
            f"Predicted Label: {pred_label} | Raw Pipeline Score: {score:.4f}")
        if ref_label is not None:
            evaluated_count += 1
            is_match = pred_label == ref_label
            if is_match:
                matched_count += 1
            print(f"Reference Label: {ref_label} | Exact Match: {is_match}")
            if ref_label == "NEUTRAL":
                print(
                    "Note: DistilBERT SST-2 is trained on binary SST-2 (POSITIVE/NEGATIVE) "
                    "and does not output a native NEUTRAL class."
                )
        print()

    if evaluated_count > 0:
        print(
            f"Reference Comparison (Supplemental Labeled Set): "
            f"{matched_count}/{evaluated_count} exact matches "
            "(note: NEUTRAL items cannot match binary POSITIVE/NEGATIVE labels directly)."
        )


def run_pretrained_model_comparison(texts: list[str]) -> None:
    """Run spaCy en_core_web_sm for tokenization, POS tagging, lemmatization, and NER."""
    try:
        nlp = spacy.load(SPACY_MODEL)
    except OSError as exc:
        raise RuntimeError(
            f"spaCy model '{SPACY_MODEL}' is not installed. "
            f"Run: uv run -- spacy download {SPACY_MODEL}"
        ) from exc

    print(f"\n=== PRE-TRAINED MODEL ({SPACY_MODEL}) RESULTS ===")
    for idx, text in enumerate(texts, start=1):
        doc = nlp(text)
        tokens_pos_lemma = [(token.text, token.pos_, token.lemma_)
                            for token in doc]
        entities = [(ent.text, ent.label_) for ent in doc.ents]

        print(f"Text {idx}: {text}")
        print(f"Token / POS / Lemma: {tokens_pos_lemma}")
        print(f"Named Entities: {entities}\n")


if __name__ == "__main__":
    primary_lines = load_dataset_texts(limit=3)
    combined_items: list[tuple[str, str | None]] = [
        (line, None) for line in primary_lines
    ] + [(text, label) for text, label in SUPPLEMENTAL_BUSINESS_SAMPLES]

    run_sentiment_analysis(combined_items)
    run_pretrained_model_comparison([text for text, _ in combined_items])
