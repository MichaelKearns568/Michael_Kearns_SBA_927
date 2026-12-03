from pathlib import Path
import string
import nltk
from nltk import ne_chunk, pos_tag
from nltk.corpus import stopwords, wordnet
from nltk.stem import PorterStemmer, WordNetLemmatizer
from nltk.tokenize import sent_tokenize, word_tokenize

NLTK_RESOURCES = [
    "punkt_tab",
    "stopwords",
    "averaged_perceptron_tagger_eng",
    "maxent_ne_chunker_tab",
    "words",
    "wordnet",
]


def ensure_nltk_resources(resources: list[str] | None = None) -> None:
    for resource in resources or NLTK_RESOURCES:
        nltk.download(resource, quiet=True)


def load_dataset(file_path: Path | None = None) -> list[str]:
    if file_path is None:
        repo_root_candidate = Path(__file__).resolve(
        ).parents[2] / "data" / "SBA927.txt"
        cwd_candidate = Path("data") / "SBA927.txt"
        file_path = repo_root_candidate if repo_root_candidate.exists() else cwd_candidate

    with file_path.open("r", encoding="utf-8") as file:
        return [line.strip() for line in file.read().splitlines() if line.strip()]


def tokenize_and_preprocess(text: str, keep_alnum: bool = True) -> list[str]:
    tokens = word_tokenize(text)
    stop_words = set(stopwords.words("english"))
    punctuation = set(string.punctuation)

    filtered_tokens: list[str] = []
    for token in tokens:
        lowered = token.lower()
        if lowered in stop_words or token in punctuation:
            continue
        is_valid = (
            token.isalnum() or token.replace(".", "", 1).isdigit()
            if keep_alnum
            else token.isalpha()
        )
        if is_valid:
            filtered_tokens.append(lowered)

    return filtered_tokens


def _get_wordnet_pos(treebank_tag: str) -> str:
    if treebank_tag.startswith("J"):
        return wordnet.ADJ
    if treebank_tag.startswith("V"):
        return wordnet.VERB
    if treebank_tag.startswith("N"):
        return wordnet.NOUN
    if treebank_tag.startswith("R"):
        return wordnet.ADV
    return wordnet.NOUN


def stem_and_lemmatize(tokens: list[str]) -> tuple[list[str], list[str]]:
    stemmer = PorterStemmer()
    lemmatizer = WordNetLemmatizer()
    pos_tagged_tokens = pos_tag(tokens)

    stemmed_tokens = [stemmer.stem(token) for token in tokens]
    lemmatized_tokens = [
        lemmatizer.lemmatize(token, pos=_get_wordnet_pos(pos))
        for token, pos in pos_tagged_tokens
    ]
    return stemmed_tokens, lemmatized_tokens


def tokenize_into_sentences(text: str) -> list[str]:
    return sent_tokenize(text)


def part_of_speech_tagging_by_sentence(sentences: list[str]) -> list[list[tuple[str, str]]]:
    return [pos_tag(word_tokenize(sentence)) for sentence in sentences]


def extract_named_entities(
    pos_tagged_sentences: list[list[tuple[str, str]]],
) -> list[tuple[str, str]]:
    named_entities: list[tuple[str, str]] = []
    for sentence in pos_tagged_sentences:
        tree = ne_chunk(sentence)
        for subtree in tree:
            if hasattr(subtree, "label"):
                entity = " ".join(word for word, _ in subtree.leaves())
                named_entities.append((entity, subtree.label()))
    return named_entities


def named_entity_recognition(text: str) -> list[tuple[str, str]]:
    sentences = tokenize_into_sentences(text)
    pos_tags = part_of_speech_tagging_by_sentence(sentences)
    return extract_named_entities(pos_tags)


def pos_tagging(text: str) -> list[tuple[str, str]]:
    sentences = tokenize_into_sentences(text)
    pos_tags: list[tuple[str, str]] = []
    for sentence in sentences:
        pos_tags.extend(pos_tag(word_tokenize(sentence)))
    return pos_tags


def main() -> None:
    ensure_nltk_resources()
    dataset = load_dataset()

    processed_dataset = [tokenize_and_preprocess(
        text, keep_alnum=True) for text in dataset]
    for i, text_tokens in enumerate(processed_dataset):
        print(f"Original Text {i + 1}: {dataset[i]}")
        print(f"Processed Tokens {i + 1}: {text_tokens}\n")

    stemmed_and_lemmatized_dataset = [
        stem_and_lemmatize(tokens) for tokens in processed_dataset
    ]
    for i, (stemmed_tokens, lemmatized_tokens) in enumerate(
        stemmed_and_lemmatized_dataset
    ):
        print(f"Original Tokens {i + 1}: {processed_dataset[i]}")
        print(f"Stemmed Tokens {i + 1}: {stemmed_tokens}")
        print(f"Lemmatized Tokens {i + 1}: {lemmatized_tokens}\n")

    ner_results_dataset = [named_entity_recognition(text) for text in dataset]
    for i, ner_results in enumerate(ner_results_dataset):
        print(f"Named Entities in Text {i + 1}: {ner_results}\n")

    pos_tags_dataset = [pos_tagging(text) for text in dataset]
    for i, pos_tags in enumerate(pos_tags_dataset):
        print(f"POS Tags in Text {i + 1}: {pos_tags}\n")


if __name__ == "__main__":
    main()
