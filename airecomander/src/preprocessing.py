"""Text preprocessing utilities for the career recommendation engine.

This module keeps text normalization logic in one place so the training
pipeline and the live user-query pipeline always behave the same way.
"""

from __future__ import annotations

import re
import string
from functools import lru_cache
from typing import Iterable

try:
    import nltk
    from nltk.corpus import stopwords
    from nltk.stem import PorterStemmer, WordNetLemmatizer
except ImportError:  # pragma: no cover - the project installs nltk in requirements.
    nltk = None
    stopwords = None
    PorterStemmer = None
    WordNetLemmatizer = None

from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

FALLBACK_STOPWORDS = set(ENGLISH_STOP_WORDS)


def _ensure_nltk_resource(resource_path: str, download_name: str) -> None:
    """Download an NLTK resource when it is missing.

    The project should work even on a fresh machine. If the download fails
    because the machine is offline, the code falls back to built-in resources.
    """

    if nltk is None:
        return

    try:
        nltk.data.find(resource_path)
    except LookupError:
        try:
            nltk.download(download_name, quiet=True)
        except Exception:
            pass


@lru_cache(maxsize=1)
def get_stopwords() -> set[str]:
    """Return a reusable English stopword set."""

    if nltk is not None and stopwords is not None:
        _ensure_nltk_resource("corpora/stopwords", "stopwords")
        try:
            return set(stopwords.words("english"))
        except LookupError:
            return FALLBACK_STOPWORDS
    return FALLBACK_STOPWORDS


@lru_cache(maxsize=1)
def get_lemmatizer() -> WordNetLemmatizer | None:
    """Create a WordNet lemmatizer when NLTK resources are available."""

    if nltk is None or WordNetLemmatizer is None:
        return None

    _ensure_nltk_resource("corpora/wordnet", "wordnet")
    _ensure_nltk_resource("corpora/omw-1.4", "omw-1.4")
    return WordNetLemmatizer()


@lru_cache(maxsize=1)
def get_stemmer() -> PorterStemmer | None:
    """Create a Porter stemmer when NLTK resources are available."""

    if nltk is None or PorterStemmer is None:
        return None
    return PorterStemmer()


def normalize_whitespace(text: str) -> str:
    """Collapse repeated spaces into a single space."""

    return re.sub(r"\s+", " ", text).strip()


def remove_punctuation(text: str) -> str:
    """Replace punctuation characters with spaces.

    Spaces are used instead of removal so multi-word skills remain readable
    before the later whitespace normalization step.
    """

    translation_table = str.maketrans({character: " " for character in string.punctuation})
    return text.translate(translation_table)


def tokenize_text(text: str) -> list[str]:
    """Tokenize a string using simple whitespace splitting.

    This is sufficient for skill keywords because the data is already short,
    structured, and domain specific.
    """

    return [token for token in text.split() if token]


def remove_stopword_tokens(tokens: Iterable[str]) -> list[str]:
    """Remove common English stopwords from a token sequence."""

    stopword_set = get_stopwords()
    return [token for token in tokens if token not in stopword_set]


def lemmatize_tokens(tokens: Iterable[str]) -> list[str]:
    """Lemmatize tokens when WordNet is available.

    If the machine cannot load WordNet, the original tokens are returned.
    """

    lemmatizer = get_lemmatizer()
    if lemmatizer is None:
        return list(tokens)

    normalized_tokens: list[str] = []
    for token in tokens:
        try:
            normalized_tokens.append(lemmatizer.lemmatize(token))
        except LookupError:
            normalized_tokens.append(token)
    return normalized_tokens


def stem_tokens(tokens: Iterable[str]) -> list[str]:
    """Stem tokens with Porter stemming when available."""

    stemmer = get_stemmer()
    if stemmer is None:
        return list(tokens)

    return [stemmer.stem(token) for token in tokens]


def preprocess_text(
    text: str,
    *,
    lowercase: bool = True,
    remove_punctuation_flag: bool = True,
    remove_stopwords_flag: bool = True,
    apply_lemmatization: bool = True,
    apply_stemming: bool = False,
) -> str:
    """Clean a text string for TF-IDF modeling.

    Parameters
    ----------
    text:
        Input string to normalize.
    lowercase:
        Convert the text to lowercase.
    remove_punctuation_flag:
        Replace punctuation characters with spaces.
    remove_stopwords_flag:
        Remove common English stopwords.
    apply_lemmatization:
        Reduce words to dictionary form when WordNet is available.
    apply_stemming:
        Optionally apply Porter stemming. This is disabled by default because
        lemmatization is easier for beginners to interpret.
    """

    if not isinstance(text, str):
        text = "" if text is None else str(text)

    cleaned_text = text
    if lowercase:
        cleaned_text = cleaned_text.lower()
    if remove_punctuation_flag:
        cleaned_text = remove_punctuation(cleaned_text)

    cleaned_text = normalize_whitespace(cleaned_text)
    tokens = tokenize_text(cleaned_text)

    if remove_stopwords_flag:
        tokens = remove_stopword_tokens(tokens)
    if apply_lemmatization:
        tokens = lemmatize_tokens(tokens)
    if apply_stemming:
        tokens = stem_tokens(tokens)

    return normalize_whitespace(" ".join(tokens))


def preprocess_skill_phrase(skill_phrase: str) -> str:
    """Preprocess a single skill phrase while preserving its meaning."""

    return preprocess_text(skill_phrase)


def preprocess_skill_sentence(skills: Iterable[str]) -> str:
    """Join multiple skill strings into one normalized sentence."""

    return preprocess_text(" ".join(skill for skill in skills if skill))
