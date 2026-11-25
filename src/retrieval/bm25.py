"""BM25 over the indexed chunk text, with an optional French Snowball stemmer (decision D14)."""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Callable

import bm25s
import numpy as np
import Stemmer
from bm25s.stopwords import STOPWORDS_FRENCH

TOKEN = re.compile(r"\w+")


def strip_accents(text: str) -> str:
    decomposed = unicodedata.normalize("NFKD", text)
    return "".join(ch for ch in decomposed if not unicodedata.combining(ch))


STOPWORDS = {strip_accents(w.lower()) for w in STOPWORDS_FRENCH}


def tokenize(text: str, stemmer: Stemmer.Stemmer | None = None) -> list[str]:
    """Lower case, split on word characters, drop stop words, stem, then remove accents.

    Stemming runs before accent removal because the Snowball rules expect French accents.
    """
    words = [w for w in TOKEN.findall(text.lower()) if strip_accents(w) not in STOPWORDS]
    if stemmer is not None:
        words = stemmer.stemWords(words)
    return [strip_accents(w) for w in words]


def build_bm25(texts: list[str], stem: bool) -> Callable[[str, int], np.ndarray]:
    """Index the texts; return a search giving the indices of the top k matching texts."""
    stemmer = Stemmer.Stemmer("french") if stem else None
    index = bm25s.BM25()
    index.index([tokenize(t, stemmer) for t in texts], show_progress=False)

    def search(query: str, k: int) -> np.ndarray:
        tokens = tokenize(query, stemmer)
        if not tokens:
            return np.array([], dtype=int)
        docs, scores = index.retrieve([tokens], k=k, show_progress=False)
        return docs[0][scores[0] > 0]  # zero-score documents come in arbitrary order

    return search
