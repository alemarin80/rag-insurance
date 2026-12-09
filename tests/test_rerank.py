"""Unit tests for the rerank search modes (bge and gte), with a fake scorer. No model, no API, no database."""

from unittest.mock import MagicMock

import pytest

from src.retrieval import search as search_module
from src.retrieval.search import RetrievedChunk

RERANK_MODES = ["hybrid_bm25_rerank", "hybrid_bm25_rerank_gte"]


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

    def scorer(pairs, mode="hybrid_bm25_rerank"):
        calls.append((mode, pairs))
        return [scores[int(text.split()[1])] for _, text in pairs]

    monkeypatch.setattr(search_module, "_cross_encoder_scores", scorer)
    return calls


@pytest.mark.parametrize("mode", RERANK_MODES)
def test_rerank_orders_candidates_by_score(mode, monkeypatch, candidates):
    use_scores(monkeypatch, {1: 0.1, 2: 0.9, 3: 0.5, 4: 0.7, 5: 0.2})
    found = search_module.search("spm", mode=mode, top_k=5, query_vector=[0.1])
    assert [c.id for c in found] == [2, 4, 3, 5, 1]
    assert [c.score for c in found] == [0.9, 0.7, 0.5, 0.2, 0.1]


@pytest.mark.parametrize("mode", RERANK_MODES)
def test_rerank_keeps_input_order_on_ties(mode, monkeypatch, candidates):
    use_scores(monkeypatch, {1: 0.5, 2: 0.9, 3: 0.5, 4: 0.9, 5: 0.5})
    found = search_module.search("spm", mode=mode, top_k=5, query_vector=[0.1])
    assert [c.id for c in found] == [2, 4, 1, 3, 5]


@pytest.mark.parametrize("mode", RERANK_MODES)
def test_rerank_returns_only_candidates_and_cuts_at_top_k(mode, monkeypatch, candidates):
    use_scores(monkeypatch, {1: 0.1, 2: 0.2, 3: 0.3, 4: 0.4, 5: 0.5})
    found = search_module.search("spm", mode=mode, top_k=3, query_vector=[0.1])
    assert [c.id for c in found] == [5, 4, 3]
    assert {c.id for c in found} <= set(range(1, 6))


@pytest.mark.parametrize("mode", RERANK_MODES)
def test_rerank_takes_20_candidates_and_scores_question_with_each_text(mode, monkeypatch, candidates):
    calls = use_scores(monkeypatch, {i: 0.0 for i in range(1, 6)})
    search_module.search("Hva er egenandelen?", mode=mode, top_k=5, query_vector=[0.1])
    assert candidates["top_k"] == search_module.RERANK_CANDIDATES == 20
    assert calls == [(mode, [("Hva er egenandelen?", f"tekst {i}") for i in range(1, 6)])]


@pytest.mark.parametrize("mode", RERANK_MODES)
def test_rerank_with_no_candidates_skips_the_scorer(mode, monkeypatch, candidates):
    monkeypatch.setattr(search_module, "_hybrid_bm25", lambda q, v, k: [])
    scorer = MagicMock()
    monkeypatch.setattr(search_module, "_cross_encoder_scores", scorer)
    assert search_module.search("spm", mode=mode, query_vector=[0.1]) == []
    scorer.assert_not_called()


@pytest.mark.parametrize("mode", RERANK_MODES)
def test_rerank_embeds_only_without_a_saved_vector(mode, monkeypatch, candidates):
    use_scores(monkeypatch, {i: 0.0 for i in range(1, 6)})
    search_module.search("spm", mode=mode, query_vector=[0.1])
    search_module.embed_query.assert_not_called()
    search_module.search("spm", mode=mode)
    search_module.embed_query.assert_called_once()


def test_vector_rerank_reorders_the_top_20_vector_results_with_the_bge_model(monkeypatch):
    seen = {}
    real_search = search_module.search

    def fake_search(query, mode="hybrid", top_k=5, query_vector=None):
        if mode == "vector":
            seen["vector"] = (top_k, query_vector)
            return [chunk(i) for i in range(1, 6)]
        return real_search(query, mode, top_k, query_vector)

    monkeypatch.setattr(search_module, "search", fake_search)
    calls = use_scores(monkeypatch, {1: 0.1, 2: 0.9, 3: 0.5, 4: 0.7, 5: 0.2})
    out = real_search("spørsmål", "vector_rerank", top_k=3, query_vector=[0.1])
    assert [c.id for c in out] == [2, 4, 3]
    assert seen["vector"] == (search_module.RERANK_CANDIDATES, [0.1])
    assert calls[0][0] == "hybrid_bm25_rerank"


def test_importing_search_does_not_import_torch():
    import sys

    assert "torch" not in sys.modules
    assert "sentence_transformers" not in sys.modules


def test_each_rerank_mode_has_its_own_pinned_model():
    models = search_module.RERANK_MODELS
    assert set(models) == set(RERANK_MODES) <= set(search_module.MODES)
    assert models["hybrid_bm25_rerank_gte"] == (
        "Alibaba-NLP/gte-multilingual-reranker-base",
        "9ba3cad4568fc0c9299265c963d1eb11df23840d",
    )
    assert models["hybrid_bm25_rerank"][1] == "953dc6f6f85a1b2dbfca4c34a2796e7dde08d41e"


@pytest.mark.parametrize("mode", RERANK_MODES)
def test_rerank_passes_its_mode_to_the_scorer(mode, monkeypatch, candidates):
    calls = use_scores(monkeypatch, {i: 0.0 for i in range(1, 6)})
    search_module.search("spm", mode=mode, query_vector=[0.1])
    assert [m for m, _ in calls] == [mode]


def test_configure_reranker_sets_the_candidate_count_used_by_vector_rerank(monkeypatch):
    monkeypatch.setattr(search_module, "RERANK_CANDIDATES", 20)
    monkeypatch.setattr(search_module, "RERANK_ONNX_INT8", False)
    seen = {}
    real_search = search_module.search

    def fake_search(query, mode="hybrid", top_k=5, query_vector=None):
        if mode == "vector":
            seen["top_k"] = top_k
            return [chunk(i) for i in range(1, 6)]
        return real_search(query, mode, top_k, query_vector)

    monkeypatch.setattr(search_module, "search", fake_search)
    use_scores(monkeypatch, {i: float(i) for i in range(1, 6)})
    search_module.configure_reranker(candidates=10)
    real_search("spm", "vector_rerank", query_vector=[0.1])
    assert seen["top_k"] == 10


def test_configure_reranker_onnx_loads_the_int8_file_and_drops_cached_models(monkeypatch, tmp_path):
    import sys
    import types

    loaded = []
    monkeypatch.setitem(sys.modules, "torch", types.SimpleNamespace(float32="f32"))
    monkeypatch.setitem(sys.modules, "sentence_transformers", types.SimpleNamespace(CrossEncoder=None))
    monkeypatch.setattr(search_module, "_load_onnx_reranker", lambda *args: loaded.append(args) or "onnx model")
    monkeypatch.setattr(search_module, "RERANK_ONNX_DIR", tmp_path)
    monkeypatch.setattr(search_module, "RERANK_CANDIDATES", 20)
    monkeypatch.setattr(search_module, "RERANK_ONNX_INT8", False)
    monkeypatch.setattr(search_module, "_rerankers", {"hybrid_bm25_rerank": "old torch model"})
    search_module.configure_reranker(onnx_int8=True)
    assert search_module.get_reranker("hybrid_bm25_rerank") == "onnx model"
    model, revision = search_module.RERANK_MODELS["hybrid_bm25_rerank"]
    assert loaded == [(tmp_path / search_module.RERANK_ONNX_FILE, model, revision)]


def test_onnx_reranker_without_the_exported_file_says_how_to_make_it(tmp_path):
    with pytest.raises(FileNotFoundError, match="export_onnx_reranker"):
        search_module._load_onnx_reranker(tmp_path / "missing.onnx", "m", "r")


def test_configure_reranker_onnx_is_only_for_the_bge_model(monkeypatch):
    monkeypatch.setattr(search_module, "RERANK_ONNX_INT8", False)
    monkeypatch.setattr(search_module, "_rerankers", {})
    search_module.configure_reranker(onnx_int8=True)
    with pytest.raises(ValueError):
        search_module.get_reranker("hybrid_bm25_rerank_gte")
    search_module.configure_reranker(onnx_int8=False)


@pytest.mark.parametrize("candidates, onnx, tag", [(20, False, ""), (10, False, "-k10"), (20, True, "-onnx8"), (10, True, "-k10-onnx8")])
def test_rerank_tag_names_the_non_default_settings_for_run_ids(monkeypatch, candidates, onnx, tag):
    monkeypatch.setattr(search_module, "RERANK_CANDIDATES", candidates)
    monkeypatch.setattr(search_module, "RERANK_ONNX_INT8", onnx)
    assert search_module.rerank_tag() == tag
