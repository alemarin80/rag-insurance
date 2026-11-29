"""Identical chunks stored once. No API, no database."""

from unittest.mock import MagicMock

from src.api.app import AskResponse, ChunkOut
from src.ingestion import ingest
from src.ingestion.ingest import dedup_key, merge_chunks, vectors_for
from src.retrieval import bm25
from src.retrieval.search import RetrievedChunk


def rows(*items):
    """(doc_name, page, chunk_index, content) in reading order."""
    return list(items)


def test_identical_texts_become_one_row_with_all_sources_in_reading_order():
    merged = merge_chunks(rows(
        ("a.pdf", 1, 0, "Egenandel er 4000 kr."),
        ("a.pdf", 2, 1, "Noe annet."),
        ("b.pdf", 3, 0, "Egenandel er 4000 kr."),
    ))
    assert [m[3] for m in merged] == ["Egenandel er 4000 kr.", "Noe annet."]
    assert merged[0][4] == [{"doc_name": "a.pdf", "page_number": 1}, {"doc_name": "b.pdf", "page_number": 3}]
    assert merged[1][4] == [{"doc_name": "a.pdf", "page_number": 2}]


def test_first_source_fills_doc_name_page_and_chunk_index():
    merged = merge_chunks(rows(("a.pdf", 4, 7, "Tekst."), ("b.pdf", 1, 0, "Tekst.")))
    assert merged == [("a.pdf", 4, 7, "Tekst.", [
        {"doc_name": "a.pdf", "page_number": 4}, {"doc_name": "b.pdf", "page_number": 1}])]


def test_texts_that_differ_only_in_the_list_mark_or_spacing_are_one_row_with_the_first_text():
    merged = merge_chunks(rows(("a.pdf", 1, 0, "• Tyveri  av sykkel"), ("b.pdf", 2, 0, "· Tyveri av\nsykkel")))
    assert len(merged) == 1
    assert merged[0][3] == "• Tyveri  av sykkel"
    assert len(merged[0][4]) == 2


def test_different_texts_stay_apart():
    merged = merge_chunks(rows(("a.pdf", 1, 0, "Egenandel 4000 kr."), ("b.pdf", 1, 0, "Egenandel 8000 kr.")))
    assert len(merged) == 2


def test_dedup_key_unifies_marks_and_collapses_whitespace():
    assert dedup_key("·  A\n b") == dedup_key("• A b")
    assert dedup_key("A") != dedup_key("B")


def test_same_source_twice_is_listed_once():
    merged = merge_chunks(rows(("a.pdf", 1, 0, "X."), ("a.pdf", 1, 1, "X.")))
    assert merged[0][4] == [{"doc_name": "a.pdf", "page_number": 1}]


def test_vectors_are_reused_for_identical_texts_and_the_api_gets_only_new_ones():
    embed = MagicMock(side_effect=lambda texts: [[9.0] for _ in texts])
    existing = {"old": [1.0], "other": [2.0]}
    vecs = vectors_for(["old", "new1", "other", "new2"], existing, embed, pause=0)
    assert vecs == [[1.0], [9.0], [2.0], [9.0]]
    embed.assert_called_once_with(["new1", "new2"])


def test_no_api_call_when_every_text_has_a_vector():
    embed = MagicMock()
    assert vectors_for(["a", "b"], {"a": [1.0], "b": [2.0]}, embed, pause=0) == [[1.0], [2.0]]
    embed.assert_not_called()


def test_dedup_setting_is_a_string_constant():
    assert isinstance(ingest.DEDUP, str) and ingest.DEDUP


def test_retrieved_chunk_carries_sources_and_defaults_to_none():
    c = RetrievedChunk(1, "a.pdf", 1, "t", 0.5, [{"doc_name": "b.pdf", "page_number": 2}])
    assert c.sources[0]["doc_name"] == "b.pdf"
    assert RetrievedChunk(1, "a.pdf", 1, "t", 0.5).sources == []


def test_bm25_results_carry_sources():
    srcs = [{"doc_name": "a.pdf", "page_number": 1}]
    index = bm25.build_index([(1, "a.pdf", 1, "sykkel stjålet erstatning", srcs), (2, "a.pdf", 2, "bil kasko", [])])
    found = bm25.bm25_search("sykkel", index=index)
    assert found[0][0] == 1 and found[0][5] == srcs
    assert RetrievedChunk(*found[0]).sources == srcs


def test_api_response_lists_all_sources_of_a_chunk():
    srcs = [{"doc_name": "a.pdf", "page_number": 1}, {"doc_name": "b.pdf", "page_number": 3}]
    chunk = ChunkOut.from_chunk(RetrievedChunk(1, "a.pdf", 1, "t", 0.5, srcs))
    r = AskResponse(is_covered_in_context=True, answer="x", citations=[], latency_ms=1, chunks=[chunk])
    assert r.model_dump()["chunks"][0]["sources"] == srcs
    assert r.model_dump()["chunks"][0]["doc_name"] == "a.pdf"
