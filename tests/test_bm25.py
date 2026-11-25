import Stemmer

from src.retrieval.bm25 import build_bm25, tokenize


def test_tokenize_lowers_drops_stop_words_and_accents():
    assert tokenize("Le délai de préavis du locataire") == ["delai", "preavis", "locataire"]


def test_tokenize_stems_before_removing_accents():
    stemmer = Stemmer.Stemmer("french")
    assert tokenize("résiliation", stemmer) == tokenize("résilier", stemmer)


def test_stemming_matches_inflected_forms():
    texts = ["Comment résilier un contrat", "Le permis de conduire", "Carte grise du véhicule"]
    assert list(build_bm25(texts, stem=True)("résiliation du contrat", 1)) == [0]
    assert list(build_bm25(texts, stem=False)("véhicules", 3)) == []
    assert list(build_bm25(texts, stem=True)("véhicules", 1)) == [2]
