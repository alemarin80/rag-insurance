"""Contextual retrieval (step 7). No API, no database; files go to tmp paths."""

from unittest.mock import MagicMock

import pytest

from src.evals.retrieval_eval import contains_answer
from src.ingestion import contexts as cx
from src.ingestion import ingest
from src.retrieval import bm25
from src.retrieval.search import RetrievedChunk

JOBS = [
    ("a.pdf", "Policy A. Tyveri dekkes.", "Tyveri dekkes."),
    ("a.pdf", "Policy A. Tyveri dekkes.", "Brann dekkes ikke."),
    ("b.pdf", "Policy B. Brann dekkes.", "Brann dekkes."),
]


def fake_call(prompt, schema, **kw):
    return schema(context=f"Kontekst {len(prompt)}"), 100, 20


def test_key_is_sha256_of_the_chunk_text():
    assert cx.chunk_key("abc") == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    assert cx.chunk_key("a") != cx.chunk_key("b")


def test_indexed_text_is_context_newline_content_and_content_alone_without_context():
    assert cx.indexed_text("Om brann.", "Tekst.") == "Om brann.\nTekst."
    assert cx.indexed_text(None, "Tekst.") == "Tekst."
    assert cx.indexed_text("", "Tekst.") == "Tekst."
    assert cx.indexed_text("  ", "Tekst.") == "Tekst."


def test_prompt_has_the_whole_policy_first_then_the_chunk():
    p = cx.build_prompt("HELE VILKÅRET", "UTDRAGET")
    assert p.startswith("<document>\nHELE VILKÅRET\n</document>")
    assert p.index("HELE VILKÅRET") < p.index("UTDRAGET")


def test_two_chunks_of_one_policy_share_the_prompt_prefix():
    a, b = cx.build_prompt("P", "ett"), cx.build_prompt("P", "to")
    prefix = cx.PREFIX.format(policy="P")
    assert a.startswith(prefix) and b.startswith(prefix)


def test_load_contexts_missing_file_is_empty(tmp_path):
    assert cx.load_contexts(tmp_path / "none.jsonl") == {}


def test_generate_writes_one_row_per_chunk_with_metadata_and_a_later_run_reuses_them(tmp_path, monkeypatch):
    monkeypatch.setattr(cx, "chunk_jobs", lambda pdf_dir: JOBS)
    path = tmp_path / "c.jsonl"
    call = MagicMock(side_effect=fake_call)
    cx.generate(path, call=call)
    assert call.call_count == 3
    rows = [__import__("json").loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    assert {r["key"] for r in rows} == {cx.chunk_key(j[2]) for j in JOBS}
    r = rows[0]
    assert r["prompt_sha256"] == cx.prompt_hash() and r["tokens_in"] == 100 and r["tokens_out"] == 20
    assert r["model"] and r["provider"] and r["doc_name"] == "a.pdf"
    again = MagicMock(side_effect=fake_call)
    cx.generate(path, call=again)
    again.assert_not_called()
    assert len(path.read_text(encoding="utf-8").splitlines()) == 3


def test_generate_resumes_after_a_failure_and_calls_only_for_missing_chunks(tmp_path, monkeypatch):
    monkeypatch.setattr(cx, "chunk_jobs", lambda pdf_dir: JOBS)
    path = tmp_path / "c.jsonl"
    calls = []

    def flaky(prompt, schema, **kw):
        calls.append(prompt)
        if len(calls) == 3:
            raise RuntimeError("boom")
        return fake_call(prompt, schema)

    with pytest.raises(RuntimeError):
        cx.generate(path, call=flaky)
    assert len(cx.load_contexts(path)) == 2
    resume = MagicMock(side_effect=fake_call)
    cx.generate(path, call=resume)
    assert resume.call_count == 1
    assert "Brann dekkes." in resume.call_args[0][0]
    assert len(cx.load_contexts(path)) == 3


def test_dry_run_makes_no_call_and_writes_nothing(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(cx, "chunk_jobs", lambda pdf_dir: JOBS)
    path = tmp_path / "c.jsonl"
    call = MagicMock()
    est = cx.generate(path, dry_run=True, call=call)
    call.assert_not_called()
    assert not path.exists()
    assert est["calls"] == 3
    assert "Dry run" in capsys.readouterr().out


def test_estimate_math_tokens_chars_over_4_and_price_table():
    jobs = [("a.pdf", "x" * 4000, "y" * 400), ("a.pdf", "x" * 4000, "z" * 400)]
    est = cx.estimate(jobs, set(), "gpt-5-nano")
    per_call = len(cx.build_prompt("x" * 4000, "y" * 400))
    assert est["calls"] == 2 and est["skipped"] == 0
    assert est["tokens_in"] == round(2 * per_call / 4)
    assert est["tokens_out"] == 2 * cx.EST_OUT_TOKENS
    assert est["cost_usd"] == pytest.approx((est["tokens_in"] * 0.05 + est["tokens_out"] * 0.40) / 1e6, rel=1e-3)
    # the second call's policy part can come from the cache
    assert est["cached_tokens_in"] == round(len(cx.PREFIX.format(policy="x" * 4000)) / 4)
    assert est["cost_cached_usd"] < est["cost_usd"]


def test_estimate_skips_chunks_that_have_a_context():
    est = cx.estimate(JOBS, {cx.chunk_key("Tyveri dekkes.")}, "gpt-5-nano")
    assert est["calls"] == 2 and est["skipped"] == 1


def test_estimate_unknown_model_has_no_cost():
    assert cx.estimate(JOBS, set(), "unknown-model")["cost_usd"] is None


def test_settings_default_to_gpt_5_mini_on_openai(monkeypatch):
    for v in ("CTX_PROVIDER", "CTX_MODEL", "LLM_PROVIDER", "LLM_MODEL"):
        monkeypatch.delenv(v, raising=False)
    assert cx.settings() == ("openai", "gpt-5-mini")
    monkeypatch.setenv("LLM_MODEL", "gpt-5-nano")
    assert cx.settings() == ("openai", "gpt-5-mini")
    monkeypatch.setenv("CTX_MODEL", "gpt-5-nano")
    assert cx.settings() == ("openai", "gpt-5-nano")


def test_context_label_is_none_without_contexts():
    assert cx.context_label(0) == "none"
    assert cx.context_label(164) == cx.CONTEXT


# --- search sees context + text; everything else sees the text ---

ROWS = [(1, "a.pdf", 1, "Sykkel stjålet fra kjeller.", []), (2, "a.pdf", 2, "Brann i bolig dekkes.", [])]


def test_bm25_finds_a_chunk_by_a_word_only_in_its_context():
    index = bm25.build_index(ROWS, ["Reiseforsikring punkt 5.3.", None])
    hits = bm25.bm25_search("reiseforsikring", 5, index=index)
    assert [h[0] for h in hits] == [1]
    assert hits[0][3] == "Sykkel stjålet fra kjeller."  # the returned content has no context


def test_bm25_without_contexts_is_unchanged():
    plain = bm25.build_index(ROWS)
    empty = bm25.build_index(ROWS, [None, ""])
    for q in ("sykkel", "brann bolig", "reiseforsikring"):
        assert bm25.bm25_search(q, 5, index=plain) == bm25.bm25_search(q, 5, index=empty)
    assert bm25.bm25_search("reiseforsikring", 5, index=plain) == []


def test_scorer_matches_on_the_chunk_text_alone_not_the_context():
    assert contains_answer("Sykkel stjålet fra kjeller.", "stjålet fra kjeller")
    assert not contains_answer("Sykkel stjålet fra kjeller.", "Reiseforsikring punkt 5.3")
    chunk = RetrievedChunk(1, "a.pdf", 1, "Sykkel stjålet fra kjeller.", 1.0)
    assert chunk.content == "Sykkel stjålet fra kjeller."


class FakeConn:
    """Collects the SQL and rows an ingest writes."""
    def __init__(self):
        self.inserted = []
        self.truncated = False

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def transaction(self):
        return self

    def execute(self, sql, *a):
        self.truncated |= "TRUNCATE" in sql

    def cursor(self):
        return self

    def executemany(self, sql, rows):
        self.sql = sql
        self.inserted = list(rows)


@pytest.fixture
def fake_ingest(monkeypatch, tmp_path):
    (tmp_path / "x.pdf").write_bytes(b"")
    conn = FakeConn()
    monkeypatch.setattr(ingest, "get_conn", lambda: conn)
    monkeypatch.setattr(ingest, "init_schema", lambda: None)
    monkeypatch.setattr(ingest, "build_rows", lambda pdfs, *size_overlap: [("x.pdf", 1, 0, "Tekst en."), ("x.pdf", 1, 1, "Tekst to.")])
    return conn, tmp_path


def test_ingest_with_contexts_embeds_context_plus_text_in_one_pass_and_stores_the_context(fake_ingest):
    conn, d = fake_ingest
    embed = MagicMock(side_effect=lambda texts: [[1.0] for _ in texts])
    ctx = {cx.chunk_key("Tekst en."): "Om en.", cx.chunk_key("Tekst to."): "Om to."}
    ingest.ingest_policies(d, embed=embed, pause=0, existing={"Tekst en.": [9.0]}, contexts=ctx)
    embed.assert_called_once_with(["Om en.\nTekst en.", "Om to.\nTekst to."])  # old vector not reused
    assert [(r[3], r[6]) for r in conn.inserted] == [("Tekst en.", "Om en."), ("Tekst to.", "Om to.")]


def test_ingest_with_a_missing_context_changes_nothing_and_embeds_nothing(fake_ingest):
    conn, d = fake_ingest
    embed = MagicMock()
    with pytest.raises(SystemExit):
        ingest.ingest_policies(d, embed=embed, pause=0, contexts={cx.chunk_key("Tekst en."): "Om en."})
    embed.assert_not_called()
    assert not conn.truncated and not conn.inserted


def test_ingest_embeds_all_texts_before_it_replaces_the_table(fake_ingest):
    conn, d = fake_ingest
    embed = MagicMock(side_effect=RuntimeError("api down"))
    ctx = {cx.chunk_key("Tekst en."): "Om en.", cx.chunk_key("Tekst to."): "Om to."}
    with pytest.raises(RuntimeError):
        ingest.ingest_policies(d, embed=embed, pause=0, contexts=ctx)
    assert not conn.truncated


def test_ingest_without_contexts_embeds_the_text_alone_and_stores_null(fake_ingest):
    conn, d = fake_ingest
    embed = MagicMock(side_effect=lambda texts: [[1.0] for _ in texts])
    ingest.ingest_policies(d, embed=embed, pause=0, existing={})
    embed.assert_called_once_with(["Tekst en.", "Tekst to."])
    assert [r[6] for r in conn.inserted] == [None, None]
