"""Unit tests for the hybrid_bm25_rerank search mode, with a fake scorer. No model, no API, no database."""

from unittest.mock import MagicMock

import pytest

from src.retrieval import search as search_module
from src.retrieval.search import RetrievedChunk


def chunk(i: int) -> RetrievedChunk:
    return RetrievedChunk(i, "a.pdf", 1, f"tekst {i}", 1 / i)


@pytest.fixture
def candidates(monkeypatch):
    """hybrid_bm25 returns chunks 1..5 in that order."""
    seen = {}

    def fake_hybrid(query, q_vec, top_k):
        seen["top_k"] = top_k
        return [chunk(i) for i in range(1, 6)]

    monkeypatch.setattr(search_module, "_hybrid_bm25", fake_hybrid)
    monkeypatch.setattr(search_module, "embed_query", MagicMock(return_value=[0.1]))
    return seen


def use_scores(monkeypatch, scores):
    """Fake scorer: scores[i] is the score of chunk i. Records the pairs it was given."""
    calls = []

    def scorer(pairs):
        calls.append(pairs)
        return [scores[int(text.split()[1])] for _, text in pairs]

    monkeypatch.setattr(search_module, "_cross_encoder_scores", scorer)
    return calls


def test_rerank_orders_candidates_by_score(monkeypatch, candidates):
    use_scores(monkeypatch, {1: 0.1, 2: 0.9, 3: 0.5, 4: 0.7, 5: 0.2})
    found = search_module.search("spm", mode="hybrid_bm25_rerank", top_k=5, query_vector=[0.1])
    assert [c.id for c in found] == [2, 4, 3, 5, 1]
    assert [c.score for c in found] == [0.9, 0.7, 0.5, 0.2, 0.1]


def test_rerank_keeps_input_order_on_ties(monkeypatch, candidates):
    use_scores(monkeypatch, {1: 0.5, 2: 0.9, 3: 0.5, 4: 0.9, 5: 0.5})
    found = search_module.search("spm", mode="hybrid_bm25_rerank", top_k=5, query_vector=[0.1])
    assert [c.id for c in found] == [2, 4, 1, 3, 5]


def test_rerank_returns_only_candidates_and_cuts_at_top_k(monkeypatch, candidates):
    use_scores(monkeypatch, {1: 0.1, 2: 0.2, 3: 0.3, 4: 0.4, 5: 0.5})
    found = search_module.search("spm", mode="hybrid_bm25_rerank", top_k=3, query_vector=[0.1])
    assert [c.id for c in found] == [5, 4, 3]
    assert {c.id for c in found} <= set(range(1, 6))


def test_rerank_takes_20_candidates_and_scores_question_with_each_text(monkeypatch, candidates):
    calls = use_scores(monkeypatch, {i: 0.0 for i in range(1, 6)})
    search_module.search("Hva er egenandelen?", mode="hybrid_bm25_rerank", top_k=5, query_vector=[0.1])
    assert candidates["top_k"] == search_module.RERANK_CANDIDATES == 20
    assert calls == [[("Hva er egenandelen?", f"tekst {i}") for i in range(1, 6)]]


def test_rerank_with_no_candidates_skips_the_scorer(monkeypatch, candidates):
    monkeypatch.setattr(search_module, "_hybrid_bm25", lambda q, v, k: [])
    scorer = MagicMock()
    monkeypatch.setattr(search_module, "_cross_encoder_scores", scorer)
    assert search_module.search("spm", mode="hybrid_bm25_rerank", query_vector=[0.1]) == []
    scorer.assert_not_called()


def test_rerank_embeds_only_without_a_saved_vector(monkeypatch, candidates):
    use_scores(monkeypatch, {i: 0.0 for i in range(1, 6)})
    search_module.search("spm", mode="hybrid_bm25_rerank", query_vector=[0.1])
    search_module.embed_query.assert_not_called()
    search_module.search("spm", mode="hybrid_bm25_rerank")
    search_module.embed_query.assert_called_once()


def test_importing_search_does_not_import_torch():
    import sys

    assert "torch" not in sys.modules
    assert "sentence_transformers" not in sys.modules
