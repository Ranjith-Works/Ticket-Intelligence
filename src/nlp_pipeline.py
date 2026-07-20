"""Phase 4: NLP preprocessing pipeline.

lowercasing -> tokenization -> stopword removal -> lemmatization -> TF-IDF.
Exposes `clean_text()` (single string) and `build_tfidf()` (fit vectorizer),
both reused by the ML trainer and the Streamlit app so preprocessing is
identical at train and inference time.

Run standalone to sanity-check:  python -m src.nlp_pipeline
"""
from __future__ import annotations
import re
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))

import nltk
from nltk.corpus import stopwords, wordnet
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize
from nltk import pos_tag
from sklearn.feature_extraction.text import TfidfVectorizer

# (find-path, download-name). Note: wordnet is stored as a .zip; nltk.data.find
# for the *directory* can report missing even when the corpus is fully usable,
# so we verify it by actually loading it rather than by path lookup.
_RESOURCES = [
    ("tokenizers/punkt", "punkt"),
    ("tokenizers/punkt_tab", "punkt_tab"),
    ("corpora/stopwords", "stopwords"),
    ("corpora/wordnet", "wordnet"),
    ("corpora/omw-1.4", "omw-1.4"),
    ("taggers/averaged_perceptron_tagger", "averaged_perceptron_tagger"),
    ("taggers/averaged_perceptron_tagger_eng", "averaged_perceptron_tagger_eng"),
]


def _wordnet_usable() -> bool:
    try:
        from nltk.corpus import wordnet as _wn
        _wn.ensure_loaded()
        return True
    except Exception:
        return False


def ensure_nltk() -> None:
    """Best-effort resource provisioning. Never raises on a blocked network if
    the resources are already cached/usable (common behind corporate proxies)."""
    for path, pkg in _RESOURCES:
        try:
            nltk.data.find(path)
            continue
        except LookupError:
            pass
        # wordnet special-case: skip the network hit if it already loads
        if pkg in {"wordnet", "omw-1.4"} and _wordnet_usable():
            continue
        try:
            nltk.download(pkg, quiet=True)
        except Exception:
            pass  # offline + already-cached elsewhere is fine; fail later if truly absent


ensure_nltk()
_LEMMATIZER = WordNetLemmatizer()
_STOP = set(stopwords.words("english"))
_TOKEN_RE = re.compile(r"[a-z]+")


def _wordnet_pos(tag: str):
    return {"J": wordnet.ADJ, "V": wordnet.VERB,
            "N": wordnet.NOUN, "R": wordnet.ADV}.get(tag[0], wordnet.NOUN)


def clean_text(text: str) -> str:
    """Full pipeline on one document -> space-joined lemmas."""
    text = str(text).lower()
    text = re.sub(r"http\S+|www\.\S+", " ", text)        # urls
    text = re.sub(r"\d+", " ", text)                      # digits
    tokens = _TOKEN_RE.findall(text)                      # tokenize + strip punct
    tokens = [t for t in tokens if t not in _STOP and len(t) > 2]
    tagged = pos_tag(tokens)
    lemmas = [_LEMMATIZER.lemmatize(tok, _wordnet_pos(tag)) for tok, tag in tagged]
    return " ".join(lemmas)


def build_tfidf(corpus, max_features: int = 3000, ngram_range=(1, 2)) -> TfidfVectorizer:
    """Fit a TF-IDF vectorizer on already-cleaned text."""
    vec = TfidfVectorizer(max_features=max_features, ngram_range=ngram_range,
                          min_df=2, sublinear_tf=True)
    vec.fit(corpus)
    return vec


if __name__ == "__main__":
    samples = [
        "I was charged TWICE for my CloudSync subscription!! See invoice #4521.",
        "The dashboard keeps timing out and crashing at https://app.co/x",
    ]
    for s in samples:
        print(f"RAW : {s}\nCLEAN: {clean_text(s)}\n")
