"""API access tests (step 17): API key, rate and daily limits, /ask/agent. No database, no API call."""

import pytest
from fastapi.testclient import TestClient

from src.api import app as api
from src.generation.rag import AskResult, RagAnswer

ANSWER = RagAnswer(is_covered_in_context=True, answer="Ja.", citations=[])


@pytest.fixture
def client(monkeypatch):
    for k in ("API_KEYS", "RATE_PER_MINUTE", "DAILY_LIMIT"):
        monkeypatch.delenv(k, raising=False)
    api._recent.clear()
    calls = {"ask": 0, "agent": 0, "today": 0}

    def fake_ask(question, mode, top_k, **kwargs):
        calls["ask"] += 1
        return AskResult(ANSWER, [], 5, 10, 2)

    def fake_agent(question):
        calls["agent"] += 1
        return AskResult(ANSWER, [], 7, 10, 2, steps=[{"round": 1, "tool": "answer"}])

    def fake_count():
        calls["today"] += 1
        return calls["today"]

    monkeypatch.setattr(api, "ask_detailed", fake_ask)
    monkeypatch.setattr(api, "ask_agent", fake_agent)
    monkeypatch.setattr(api, "count_today", fake_count)
    c = TestClient(api.app)  # not a context manager, so the startup (database, BM25) doesn't run
    c.calls = calls
    return c


def ask(client, key=None, path="/ask"):
    return client.post(path, json={"question": "Er glass dekket?"}, headers={"X-API-Key": key} if key else {})


def test_no_keys_set_needs_no_key(client):
    assert ask(client).status_code == 200


@pytest.mark.parametrize("keys", [None, " , "])
def test_hosted_api_refuses_to_start_without_keys(monkeypatch, keys):
    from src.retrieval import bm25

    monkeypatch.setenv("API_REQUIRE_KEY", "1")
    if keys is None:
        monkeypatch.delenv("API_KEYS", raising=False)
    else:
        monkeypatch.setenv("API_KEYS", keys)
    monkeypatch.setattr(api, "init_schema", lambda: None)
    monkeypatch.setattr(bm25, "get_index", lambda: None)
    with pytest.raises(RuntimeError, match="API_KEYS"):
        with TestClient(api.app):
            pass


def test_hosted_api_starts_with_key_without_schema_writes(monkeypatch):
    from src.retrieval import bm25

    monkeypatch.setenv("API_REQUIRE_KEY", "1")
    monkeypatch.setenv("API_KEYS", "key")
    monkeypatch.setenv("API_INIT_SCHEMA", "0")
    monkeypatch.setattr(api, "init_schema", lambda: pytest.fail("runtime attempted schema setup"))
    monkeypatch.setattr(bm25, "get_index", lambda: None)
    with TestClient(api.app) as client:
        assert client.get("/").status_code == 200


def test_runtime_database_connection_does_not_issue_schema_sql(monkeypatch):
    from src.ingestion import db

    connection = object()  # does not implement execute()
    monkeypatch.setenv("DATABASE_URL", "unused")
    monkeypatch.setattr(db.psycopg, "connect", lambda *args, **kwargs: connection)
    monkeypatch.setattr(db, "register_vector", lambda conn: None)
    assert db.get_conn() is connection


def test_key_is_checked(client, monkeypatch):
    monkeypatch.setenv("API_KEYS", "first, second")
    assert ask(client).status_code == 401
    assert ask(client, "wrong").status_code == 401
    assert ask(client, "second").status_code == 200
    assert client.calls["ask"] == 1  # the refused requests never reached the model


def test_root_is_open_and_carries_the_note(client, monkeypatch):
    monkeypatch.setenv("API_KEYS", "k")
    r = client.get("/")
    assert r.status_code == 200 and "Not affiliated with Fremtind" in r.json()["note"]


def test_feedback_needs_the_key(client, monkeypatch):
    monkeypatch.setenv("API_KEYS", "k")
    r = client.post("/feedback", json={"question": "q", "answer": "a", "rating": 1})
    assert r.status_code == 401


def test_rate_limit_per_key(client, monkeypatch):
    monkeypatch.setenv("API_KEYS", "a,b")
    monkeypatch.setenv("RATE_PER_MINUTE", "2")
    assert [ask(client, "a").status_code for _ in range(3)] == [200, 200, 429]
    assert ask(client, "b").status_code == 200  # another key has its own limit


def test_daily_limit_counts_all_keys(client, monkeypatch):
    monkeypatch.setenv("API_KEYS", "a,b")
    monkeypatch.setenv("DAILY_LIMIT", "2")
    assert [ask(client, k).status_code for k in ("a", "b", "a")] == [200, 200, 429]
    assert client.calls["ask"] == 2


def test_agent_returns_its_steps(client, monkeypatch):
    monkeypatch.setenv("API_KEYS", "k")
    r = ask(client, "k", path="/ask/agent")
    assert r.status_code == 200 and r.json()["steps"] == [{"round": 1, "tool": "answer"}]
    assert r.json()["answer"] == "Ja." and client.calls["today"] == 1


def test_agent_on_a_provider_without_function_calling(client, monkeypatch):
    def wrong_provider(question):
        raise SystemExit("The agent uses OpenAI function calling (openai or azure); LLM_PROVIDER is gemini.")

    monkeypatch.setattr(api, "ask_agent", wrong_provider)
    r = ask(client, path="/ask/agent")
    assert r.status_code == 503 and "LLM_PROVIDER is gemini" in r.json()["detail"]
