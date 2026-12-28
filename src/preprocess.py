"""Configurable text cleaning, shared by all models.

    from src.preprocess import preprocess
    preprocess("WASHINGTON (Reuters) - Visit https://t.co/x", strip_source=True)
"""
import re
from functools import lru_cache

URL = re.compile(r"https?://\S+|www\.\S+|pic\.twitter\.com/\S+", re.IGNORECASE)
NUMBER = re.compile(r"\d+(?:[.,]\d+)*")
PUNCT = re.compile(r"[^\w\s]|_")
WORD = re.compile(r"\w+")
SPACES = re.compile(r"\s+")

# Source marks, removed by strip_source=True.
DATELINE = re.compile(r"^\s*[^\n]{0,80}?\(Reuters\)\s*[-–—]?\s*")   # "WASHINGTON (Reuters) - "
CREDIT = re.compile(r"(?:Featured image|Feature image|Photo(?:s)?(?: by| credit)?|Image)\s*"
                    r"(?:via|by|:|credit)?[^\n]{0,80}?(?:Getty Images|screen ?(?:shot|capture|grab))\.?",
                    re.IGNORECASE)                                       # "Featured image via X/Getty Images"
SOURCE_WORDS = re.compile(r"\(?Reuters\)?|featured? image|Getty Images|\bvia\b", re.IGNORECASE)


@lru_cache(maxsize=1)
def _stopwords() -> frozenset:
    from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
    return ENGLISH_STOP_WORDS


@lru_cache(maxsize=1)
def _wordnet():
    import nltk
    from nltk.stem import WordNetLemmatizer
    try:
        nltk.data.find("corpora/wordnet.zip")
    except LookupError:
        nltk.download("wordnet", quiet=True)
    return WordNetLemmatizer()


@lru_cache(maxsize=200_000)
def _lemma(word: str) -> str:
    """Noun lemma, then verb lemma: "taxes" -> "tax", "running" -> "run"."""
    lemmatizer = _wordnet()
    return lemmatizer.lemmatize(lemmatizer.lemmatize(word, "n"), "v")


def strip_source_marks(text: str) -> str:
    """Remove the marks that reveal the publisher (Reuters dateline, image credits, "via")."""
    return SOURCE_WORDS.sub(" ", CREDIT.sub(" ", DATELINE.sub("", text)))


def preprocess(text: str, lower: bool = True, remove_urls: bool = True, remove_numbers: bool = False,
               remove_punct: bool = False, remove_stopwords: bool = False, lemmatize: bool = False,
               strip_source: bool = False) -> str:
    """Clean one text. Source marks are removed first because their patterns need case and punctuation."""
    if strip_source:
        text = strip_source_marks(text)
    if remove_urls:
        text = URL.sub(" ", text)
    if remove_numbers:
        text = NUMBER.sub(" ", text)
    if remove_punct:
        text = PUNCT.sub(" ", text)
    if lower:
        text = text.lower()
    if remove_stopwords:
        stop = _stopwords()
        text = WORD.sub(lambda m: "" if m[0].lower() in stop else m[0], text)
    if lemmatize:
        text = WORD.sub(lambda m: _lemma(m[0]), text)
    return SPACES.sub(" ", text).strip()
