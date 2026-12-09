"""Fast unit tests for chunking, schemas, and API validation (no API credits used)."""

from fastapi.testclient import TestClient
from src.ingestion.ingest import chunk_text
from src.generation.rag import RagAnswer, Citation
from src.api.app import app

client = TestClient(app)


def test_chunk_text_splits_with_overlap():
    text = " ".join(["forsikring"] * 300)
    chunks = chunk_text(text)
    assert len(chunks) > 1
    assert all(len(c) <= 1200 for c in chunks)


def test_the_model_sees_a_flag_named_for_the_excerpts_not_for_insurance_cover():
    # "is_covered_in_context" was read as insurance cover: a correct "Nei, ikke dekket" answer came back
    # flagged false, so the API dropped its citations and logged a refusal.
    props = RagAnswer.model_json_schema()["properties"]
    assert "is_covered_in_context" not in props
    flag = props["excerpts_answer_question"]
    assert "not covered" in flag["description"]


def test_the_model_field_maps_to_the_name_the_code_and_api_use():
    ans = RagAnswer.model_validate_json('{"excerpts_answer_question": true, "answer": "Nei.", "citations": []}')
    assert ans.is_covered_in_context is True
    assert RagAnswer(is_covered_in_context=False, answer="x", citations=[]).is_covered_in_context is False


def test_prompt_says_a_not_covered_answer_is_still_an_answer():
    from src.generation.rag import PROMPT

    assert "excerpts_answer_question" in PROMPT
    assert "not covered" in PROMPT


def test_prompt_asks_to_mark_left_out_words_in_quotes():
    # q039: the model joined a list heading to its third bullet without "...", so the verbatim check blocked
    # a correct answer. The citation check accepts quotes shortened with "...".
    from src.generation.agent import INSTRUCTIONS as agent_prompt
    from src.generation.rag import PROMPT

    for prompt in (PROMPT, agent_prompt):
        assert "word for word" in prompt
        assert "..." in prompt


def test_rag_answer_schema_refusal():
    ans = RagAnswer(
        is_covered_in_context=False,
        answer="Ikke funnet i vilkårene.",
        citations=[],
    )
    assert ans.is_covered_in_context is False
    assert ans.citations == []


def test_rag_answer_schema_with_citation():
    ans = RagAnswer(
        is_covered_in_context=True,
        answer="Egenandelen er 4000 kr.",
        citations=[Citation(doc_name="bil.pdf", page_number=2, quote="Egenandel 4000 kr")],
    )
    assert ans.citations[0].page_number == 2


def test_feedback_validation_rejects_bad_rating():
    res = client.post("/feedback", json={"question": "q", "answer": "a", "rating": 5})
    assert res.status_code == 422

def test_embed_batch_returns_one_vector_per_text(monkeypatch):
    """Regression: a merged embedding once made ingest keep 1 of every 50 chunks."""
    from types import SimpleNamespace
    import pytest
    from src.ingestion import ingest

    class FakeModels:
        def __init__(self, n):
            self.n = n

        def embed_content(self, model, contents, config):
            assert all(hasattr(c, "parts") for c in contents)  # one Content per text
            return SimpleNamespace(embeddings=[SimpleNamespace(values=[0.0]) for _ in range(self.n)])

    monkeypatch.setattr(ingest, "client", SimpleNamespace(models=FakeModels(3)))
    assert len(ingest.embed_batch(["a", "b", "c"])) == 3

    monkeypatch.setattr(ingest, "client", SimpleNamespace(models=FakeModels(1)))
    with pytest.raises(AssertionError):
        ingest.embed_batch(["a", "b", "c"])
