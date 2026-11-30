"""Unit tests for src.evals.generation_eval: pure checks, the question draw, grading and judging with fakes."""

import json
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from pydantic import ValidationError

from src.evals import generation_eval as ge
from src.generation import rag

CHUNKS = [
    {"id": 1, "doc_name": "bil.pdf", "page_number": 3, "content": "Egenandelen er  4000 kr.\nVed tyveri gjelder  annet.",
     "sources": [{"doc_name": "bil.pdf", "page_number": 3}, {"doc_name": "kasko.pdf", "page_number": 7}]},
    {"id": 2, "doc_name": "bil.pdf", "page_number": 4, "content": "Noe helt annet.", "sources": []},
]
ANSWER = "Egenandelen er 4000 kr."


def cite(doc="bil.pdf", page=3, quote="egenandelen er 4000 kr"):
    return {"doc_name": doc, "page_number": page, "quote": quote}


def q(**kw):
    base = {"id": "q1", "type": "exact_lookup", "question": "Hva er egenandelen?", "answer": ANSWER, "gold_policy": ["bil.pdf"]}
    return base | kw


# --- checks ---

def test_right_policy():
    assert ge.check_right_policy([cite()], ["bil.pdf"])
    assert ge.check_right_policy([cite(), cite("kasko.pdf")], ["bil.pdf"])
    assert not ge.check_right_policy([cite("kasko.pdf")], ["bil.pdf"])
    assert ge.other_policy_citations([cite(), cite("kasko.pdf")], ["bil.pdf"]) == ["kasko.pdf"]
    assert not ge.check_right_policy([], ["bil.pdf"])


def test_quote_real_ignores_case_and_spacing():
    assert ge.check_quote_real([cite(quote="Egenandelen er 4000 KR. Ved tyveri")], CHUNKS)
    assert not ge.check_quote_real([cite(quote="Egenandelen er 9000 kr")], CHUNKS)
    assert not ge.check_quote_real([cite(quote="  ")], CHUNKS)
    assert not ge.check_quote_real([], CHUNKS)


def test_quote_must_be_in_a_single_chunk():
    assert not ge.check_quote_real([cite(quote="4000 kr. Noe helt annet")], CHUNKS)


def test_page_real_includes_merged_sources():
    assert ge.check_page_real([cite(page=3)], CHUNKS)
    assert ge.check_page_real([cite("kasko.pdf", 7)], CHUNKS)  # extra source of the merged copy
    assert not ge.check_page_real([cite("kasko.pdf", 3)], CHUNKS)
    assert not ge.check_page_real([cite(page=99)], CHUNKS)
    assert not ge.check_page_real([], CHUNKS)


def test_cites_answer():
    assert ge.check_cites_answer([cite(page=3)], CHUNKS, ANSWER)
    assert ge.check_cites_answer([cite("kasko.pdf", 7)], CHUNKS, ANSWER)  # via the merged source
    assert not ge.check_cites_answer([cite(page=4)], CHUNKS, ANSWER)
    assert not ge.check_cites_answer([], CHUNKS, ANSWER)


def test_context_recall():
    assert ge.check_context_recall(CHUNKS, ANSWER)
    assert not ge.check_context_recall(CHUNKS[1:], ANSWER)


def test_refusal():
    assert ge.check_refusal(is_covered=False, is_trap=True)
    assert not ge.check_refusal(is_covered=True, is_trap=True)
    assert ge.check_refusal(is_covered=True, is_trap=False)
    assert not ge.check_refusal(is_covered=False, is_trap=False)


def test_run_checks_answerable_and_trap():
    got = ge.run_checks(q(), True, [cite()], CHUNKS, answer="Egenandelen er 4000 kr.")
    assert got == dict.fromkeys(ge.CHECKS, True)
    trap = ge.run_checks(q(type="trap", answer=None, gold_policy=[]), False, [], CHUNKS)
    assert trap["refusal"] is True and trap["right_policy"] is None and trap["context_recall"] is None


def test_summarize_checks_skips_not_applicable():
    rows = [{"checks": ge.run_checks(q(), True, [cite()], CHUNKS)},
            {"checks": ge.run_checks(q(type="trap", answer=None, gold_policy=[]), True, [], [])}]
    s = ge.summarize_checks(rows)
    assert s["refusal"] == {"passed": 1, "of": 2}
    assert s["quote_real"] == {"passed": 1, "of": 1}


# --- questions ---

def pool():
    rows = []
    for t in ("exact_lookup", "messy_user", "exclusion_edge"):
        for i in range(9):
            rows.append({"id": f"{t[:2]}{i}", "type": t, "question": f"{t} {i}?", "gold_pages": [f"d{i}.pdf#p1", f"d{i}.pdf#p2"],
                         "split": "dev" if i < 7 else "test", "dropped": i == 0, "answer": f"svar {i}"})
    rows.append({"id": "noans", "type": "messy_user", "question": "x", "gold_pages": ["a.pdf#p1"], "split": "dev", "dropped": False})
    return rows


def test_draw_is_fixed_balanced_and_clean():
    a, b = ge.draw_questions(pool()), ge.draw_questions(list(reversed(pool())))
    assert a == b  # independent of input order
    assert len(a) == 15
    for t in ("exact_lookup", "messy_user", "exclusion_edge"):
        assert sum(r["type"] == t for r in a) == 5
    assert all(not r["id"].endswith("0") and r["id"] != "noans" for r in a)
    assert all(r["gold_policy"] == [f"d{r['id'][-1]}.pdf"] for r in a)  # doc names, deduplicated


def test_draw_fails_with_too_few():
    with pytest.raises(SystemExit):
        ge.draw_questions(pool()[:10])


def test_trap_rows_use_old_and_new():
    old = [{"type": "trap", "question": k} for k in ge.OLD_TRAP_WORDS] + [{"type": "exact_lookup", "question": "no"}]
    traps = ge.trap_rows(old)
    assert [t["id"] for t in traps] == ["t01", "t02", "t03", "t04", "t05"]
    assert all(t["type"] == "trap" and t["gold_policy"] == [] for t in traps)


def test_key_word_hits_whole_words():
    texts = {"a.pdf": "Hund og hundre. Tannlege.", "b.pdf": "ingenting"}
    hits = ge.key_word_hits(["hund", "katt", "tann"], texts)
    assert hits["hund"] == {"a.pdf": 2}  # a word prefix counts
    assert hits["katt"] == {}
    assert hits["tann"] == {"a.pdf": 1}


# --- embeddings and run guard ---

@pytest.fixture
def env(monkeypatch, tmp_path):
    for name, file in (("QUESTIONS_PATH", "gq.jsonl"), ("GRADES_PATH", "grades.jsonl"), ("RUNS_LOG", "runs.jsonl"), ("RUNS_DIR", "runs")):
        monkeypatch.setattr(ge, name, tmp_path / file)
    monkeypatch.setattr(ge.rev, "EMBEDDINGS_PATH", tmp_path / "emb.jsonl")
    return tmp_path


def test_missing_embeddings_stop_before_any_call(env, monkeypatch):
    ge.write_jsonl(ge.QUESTIONS_PATH, [q(), q(id="t1", type="trap", question="Fjernt spørsmål?")])
    ge.write_jsonl(ge.rev.EMBEDDINGS_PATH, [{"model": ge.EMBED_MODEL, "dim": ge.EMBED_DIM, "question": "Hva er egenandelen?", "ms": 1, "vector": [0.1]}])
    ask, embed = MagicMock(), MagicMock()
    monkeypatch.setattr(ge, "ask_detailed", ask)
    monkeypatch.setattr(ge.rev, "embed_query", embed)
    with pytest.raises(SystemExit) as e:
        ge.run(allow_dirty=True)
    assert "Fjernt spørsmål?" in str(e.value) and "Hva er egenandelen?" not in str(e.value)
    ask.assert_not_called()
    embed.assert_not_called()


def test_cached_vectors_ignores_other_model(env):
    ge.write_jsonl(ge.rev.EMBEDDINGS_PATH, [{"model": "old", "dim": ge.EMBED_DIM, "question": "a", "ms": 1, "vector": [1]}])
    assert ge.cached_vectors(["a"]) == ({}, ["a"])


def test_run_logs_record_and_details(env, monkeypatch):
    ge.write_jsonl(ge.QUESTIONS_PATH, [q(), q(id="t1", type="trap", question="Fjernt?", answer=None, gold_policy=[])])
    ge.write_jsonl(ge.rev.EMBEDDINGS_PATH, [{"model": ge.EMBED_MODEL, "dim": ge.EMBED_DIM, "question": t, "ms": 1, "vector": [0.1]} for t in ("Hva er egenandelen?", "Fjernt?")])
    chunks = [SimpleNamespace(id=c["id"], doc_name=c["doc_name"], page_number=c["page_number"], content=c["content"], sources=c["sources"]) for c in CHUNKS]
    answers = iter([
        rag.RagAnswer(is_covered_in_context=True, answer="4000 kr", citations=[rag.Citation(doc_name="bil.pdf", page_number=3, quote="Egenandelen er 4000 kr.")]),
        rag.RagAnswer(is_covered_in_context=False, answer="Ikke funnet", citations=[]),
    ])
    calls = []

    def fake_ask(question, mode, top_k, query_vector):
        calls.append((mode, top_k, query_vector))
        return rag.AskResult(next(answers), chunks, 120, 1000, 300)

    monkeypatch.setattr(ge, "ask_detailed", fake_ask)
    monkeypatch.setattr(ge.rev, "git_state", lambda: ("abc123", []))
    monkeypatch.setattr(ge, "context_in_use", lambda: "none")
    monkeypatch.setattr(ge.rev, "load_chunks", lambda: CHUNKS)
    monkeypatch.setattr(ge.rev, "save_chunk_snapshot", lambda h: env / f"{h}.jsonl")
    monkeypatch.setattr(ge, "resolve", lambda role: ("openai", "gpt-5-mini" if role == "llm" else "gpt-5-nano"))
    monkeypatch.setattr(ge, "resolve_effort", lambda role: "low")
    import src.retrieval.bm25 as bm25

    monkeypatch.setattr(bm25, "get_index", lambda: None)  # no database in CI
    rec = ge.run()
    assert calls == [("hybrid_bm25", 5, [0.1])] * 2
    assert rec["checks"]["refusal"] == {"passed": 2, "of": 2}
    assert rec["tokens_in"] == 2000 and rec["tokens_out"] == 600
    assert rec["generator"] == {"provider": "openai", "model": "gpt-5-mini", "effort": "low"}
    assert rec["commit"] == "abc123" and rec["prompt_sha256"] == ge.prompt_hash()
    assert ge.read_jsonl(ge.RUNS_LOG)[0]["run_id"] == rec["run_id"]
    assert len(ge.load_run(rec["run_id"])) == 2


# --- prompt refactor keeps the API prompt ---

def test_build_prompt_labels_file_and_page_separately():
    c = SimpleNamespace(doc_name="bil.pdf", page_number=3, content="tekst")
    p = rag.build_prompt("Spm?", [c])
    assert "Policy excerpts:\n[Dokument: bil.pdf, side: 3]\ntekst\n\nQuestion: Spm?" in p
    assert p.startswith("You are an insurance policy assistant.")
    assert "| side" not in p


def test_answer_model_allows_only_retrieved_files():
    model = rag.build_answer_model(["bil.pdf", "reise.pdf", "bil.pdf"])
    ok = model.model_validate({"is_covered_in_context": True, "answer": "a",
                               "citations": [{"doc_name": "bil.pdf", "page_number": 2, "quote": "q"}]})
    assert isinstance(ok, rag.RagAnswer) and isinstance(ok.citations[0], rag.Citation)
    with pytest.raises(ValidationError):
        model.model_validate({"is_covered_in_context": True, "answer": "a",
                              "citations": [{"doc_name": "bil.pdf | side 2", "page_number": 2, "quote": "q"}]})
    enum = model.model_json_schema()["$defs"]["Citation"]["properties"]["doc_name"]["enum"]
    assert enum == ["bil.pdf", "reise.pdf"]
    assert rag.build_answer_model([]) is rag.RagAnswer


def test_ask_detailed_restricts_citations_to_retrieved_files(monkeypatch):
    chunks = [SimpleNamespace(doc_name="bil.pdf", page_number=1, content="x", sources=[])]
    monkeypatch.setattr(rag, "search", lambda *a, **k: chunks)
    seen = {}

    def fake(prompt, schema, **k):
        seen["schema"] = schema
        return rag.RagAnswer(is_covered_in_context=False, answer="", citations=[]), 1, 2

    monkeypatch.setattr(rag, "generate_structured_usage", fake)
    rag.ask_detailed("Spm?")
    with pytest.raises(ValidationError):
        seen["schema"].model_validate({"is_covered_in_context": True, "answer": "a",
                                       "citations": [{"doc_name": "reise.pdf", "page_number": 1, "quote": "q"}]})


def test_ask_detailed_passes_query_vector(monkeypatch):
    search = MagicMock(return_value=[])
    monkeypatch.setattr(rag, "search", search)
    monkeypatch.setattr(rag, "generate_structured_usage", lambda *a, **k: (rag.RagAnswer(is_covered_in_context=False, answer="", citations=[]), 1, 2))
    rag.ask_detailed("Spm?", mode="hybrid_bm25", top_k=5, query_vector=[0.5])
    search.assert_called_once_with("Spm?", mode="hybrid_bm25", top_k=5, query_vector=[0.5])
    rag.ask_detailed("Spm?")
    assert search.call_args.kwargs["query_vector"] is None


# --- grading ---

def fake_run(env):
    rows = [{"id": "q1", "type": "exact_lookup", "question": "Hva er egenandelen?", "is_covered": True, "answer": "4000 kr", "citations": [cite()], "chunks": CHUNKS, "checks": {}},
            {"id": "t1", "type": "trap", "question": "Fjernt?", "is_covered": False, "answer": "Ikke funnet", "citations": [], "chunks": CHUNKS, "checks": {}}]
    ge.write_jsonl(ge.RUNS_DIR / "r1.jsonl", rows)
    ge.write_jsonl(ge.QUESTIONS_PATH, [q(), q(id="t1", type="trap", question="Fjernt?", answer=None, gold_policy=[])])
    return rows


def test_grade_is_resumable_and_keyed_by_run(env):
    fake_run(env)
    inputs = iter(["c", "q"])
    ge.grade("r1", ask=lambda prompt: next(inputs), out=lambda *a: None)
    saved = ge.read_jsonl(ge.GRADES_PATH)
    assert [(g["question_id"], g["run_id"], g["grade"]) for g in saved] == [("q1", "r1", "correct")]
    assert [r["id"] for r in ge.todo_grades(ge.load_run("r1"), "r1", saved)] == ["t1"]
    assert len(ge.todo_grades(ge.load_run("r1"), "other", saved)) == 2  # a later run reuses no grades
    inputs = iter(["w", "", "w", "mangler kilde"])
    ge.grade("r1", ask=lambda prompt: next(inputs), out=lambda *a: None)
    last = ge.read_jsonl(ge.GRADES_PATH)[-1]
    assert (last["question_id"], last["grade"], last["note"]) == ("t1", "wrong", "mangler kilde")


# --- judge and report ---

def test_judge_prompt_uses_reference_and_trap_rule():
    r = {"type": "exact_lookup", "answer": "4000 kr", "is_covered": True, "citations": [cite()]}
    assert ANSWER in ge.judge_prompt(q(), r)
    t = {"type": "trap", "answer": "Ikke funnet", "is_covered": False, "citations": []}
    assert "refuses" in ge.judge_prompt(q(type="trap", answer=None), t)


def test_judge_v2_prompt_has_passage_and_traps_have_none():
    passage = ge.reference_passage(q(), CHUNKS)
    assert passage.startswith("[bil.pdf side 3]") and "Egenandelen er" in passage
    r = {"type": "exact_lookup", "answer": "4000 kr", "is_covered": True, "citations": [cite()]}
    assert passage in ge.judge_prompt(q(), r, passage)
    assert ge.reference_passage(q(type="trap", answer=None), CHUNKS) is None
    t = {"type": "trap", "answer": "Ikke funnet", "is_covered": False, "citations": []}
    assert "Policy passage" not in ge.judge_prompt(q(type="trap", answer=None), t, None)


def test_judge_v3_changes_only_the_trap_rule():
    t = {"type": "trap", "answer": "Ikke funnet", "is_covered": False, "citations": []}
    trap = q(type="trap", answer=None)
    assert ge.TRAP_RULE in ge.judge_prompt(trap, t, None, 2) and ge.TRAP_RULE not in ge.judge_prompt(trap, t, None, 3)
    assert "isn't in the excerpts counts as a refusal" in ge.judge_prompt(trap, t, None, 3)
    assert ge.judge_prompt(trap, t) == ge.judge_prompt(trap, t, None, 1) == ge.judge_prompt(trap, t, None, 2)
    r = {"type": "exact_lookup", "answer": "4000 kr", "is_covered": True, "citations": [cite()]}
    passage = ge.reference_passage(q(), CHUNKS)
    assert ge.judge_prompt(q(), r, passage, 3) == ge.judge_prompt(q(), r, passage, 2)
    assert ge.judge_file("r1", 3, votes=3).name == "r1.judge-v3-x3.jsonl"


def test_reference_passage_prefers_source_policy():
    chunks = [{"doc_name": "a.pdf", "page_number": 1, "content": "Svaret står her.", "sources": []},
              {"doc_name": "bil.pdf", "page_number": 9, "content": "Svaret står her.", "sources": []}]
    assert ge.reference_passage(q(answer="Svaret står her.", gold_policy=["bil.pdf"]), chunks).startswith("[bil.pdf side 9]")


def test_judge_file_names_per_version():
    assert ge.judge_file("r1", 1).name == "r1.judge.jsonl" and ge.judge_file("r1", 2).name == "r1.judge-v2.jsonl"


def test_judge_resumes_and_saves_tokens(env, monkeypatch):
    fake_run(env)
    monkeypatch.setattr(ge, "check_judge_differs", lambda: None)
    monkeypatch.setattr(ge, "resolve", lambda role: ("openai", "gpt-5-nano"))
    call = MagicMock(return_value=(ge.JudgeGrade(grade="correct", reason="ok"), 400, 100))
    ge.judge("r1", call=call, version=1)
    ge.judge("r1", call=call, version=1)
    assert call.call_count == 2  # the second pass finds both graded
    rows = ge.read_jsonl(ge.judge_file("r1"))
    assert [(j["question_id"], j["tokens_in"]) for j in rows] == [("q1", 400), ("t1", 400)]


def test_majority_vote():
    assert ge.majority(["wrong", "wrong", "wrong"]) == "wrong"
    assert ge.majority(["correct", "wrong", "correct"]) == "correct"
    assert ge.majority(["correct", "wrong", "partly"]) == "partly"
    assert ge.majority(["correct", "wrong"]) == "partly"


def test_judge_file_names_for_votes_and_passes():
    assert ge.judge_file("r1", 2, votes=3).name == "r1.judge-v2-x3.jsonl"
    assert ge.judge_file("r1", 2, votes=3, pass_no=2).name == "r1.judge-v2-x3-p2.jsonl"
    assert ge.judge_file("r1", 2, votes=1, pass_no=2).name == "r1.judge-v2.jsonl"


def test_judge_votes_keeps_each_vote_and_resumes(env, monkeypatch):
    fake_run(env)
    monkeypatch.setattr(ge, "check_judge_differs", lambda: None)
    monkeypatch.setattr(ge, "resolve", lambda role: ("openai", "gpt-5-nano"))
    grades = iter(["correct", "wrong", "correct", "wrong", "partly", "correct"])
    call = MagicMock(side_effect=lambda *a, **k: (ge.JudgeGrade(grade=next(grades), reason="r"), 400, 100))
    ge.judge("r1", call=call, version=1, votes=3)
    ge.judge("r1", call=call, version=1, votes=3)
    assert call.call_count == 6  # the second pass finds both graded
    rows = ge.read_jsonl(ge.judge_file("r1", 1, votes=3))
    assert [j["grade"] for j in rows] == ["correct", "partly"]
    assert [v["grade"] for v in rows[1]["votes"]] == ["wrong", "partly", "correct"]
    assert rows[0]["tokens_in"] == 1200 and rows[0]["tokens_out"] == 300


def test_judge_one_vote_writes_the_old_line(env, monkeypatch):
    fake_run(env)
    monkeypatch.setattr(ge, "check_judge_differs", lambda: None)
    monkeypatch.setattr(ge, "resolve", lambda role: ("openai", "gpt-5-nano"))
    call = MagicMock(return_value=(ge.JudgeGrade(grade="correct", reason="ok"), 400, 100))
    ge.judge("r1", call=call, version=1, votes=1)
    row = ge.read_jsonl(ge.judge_file("r1"))[0]
    assert set(row) == {"question_id", "run_id", "judge_version", "grade", "reason", "tokens_in", "tokens_out", "provider", "model"}


def test_agreement_lists_disagreements():
    a = ge.agreement({"a": "correct", "b": "wrong", "c": "partly"}, {"a": "correct", "b": "correct", "c": "partly"})
    assert (a["n"], a["match"]) == (3, 2) and a["disagreements"] == [("b", "wrong", "correct")]
    assert ge.agreement({}, {})["share"] is None


def test_cost_and_estimate():
    assert ge.cost_usd("openai", "gpt-5-mini", 1_000_000, 1_000_000) == pytest.approx(2.25)
    assert ge.cost_usd("openai", "unknown", 1, 1) is None
    est = ge.estimate_tokens(["x" * 400] * 20)
    assert est["calls_generator"] == 20 and est["generator_in"] == 2000 and est["generator_out"] == 20 * ge.EST_GEN_OUT


def test_report_prints_agreement(env, monkeypatch):
    rows = fake_run(env)
    rec = {"run_id": "r1", "commit": "abc1234", "dirty": False, "generator": {"provider": "openai", "model": "gpt-5-mini", "effort": "low"},
           "prompt_sha256": "0" * 64, "checks": ge.summarize_checks([{"checks": ge.run_checks(q(), True, [cite()], CHUNKS)}]),
           "tokens_in": 10, "tokens_out": 5, "cost_usd": None, "latency_ms": {"median": 1, "p95": 2}}
    ge.write_jsonl(ge.RUNS_LOG, [rec])
    ge.write_jsonl(ge.GRADES_PATH, [{"question_id": "q1", "run_id": "r1", "grade": "correct", "note": ""}, {"question_id": "t1", "run_id": "r1", "grade": "wrong", "note": "x"}])
    ge.write_jsonl(ge.judge_file("r1"), [{"question_id": i, "run_id": "r1", "grade": "correct", "reason": "bra", "tokens_in": 1, "tokens_out": 1, "provider": "openai", "model": "gpt-5-nano"} for i in ("q1", "t1")])
    lines = []
    ge.report("r1", out=lines.append)
    text = "\n".join(lines)
    assert "1 of 2 exact matches" in text and "t1: human wrong, judge correct" in text
    assert len(rows) == 2


def test_quote_real_accepts_parts_in_order():
    assert ge.check_quote_real([cite(quote="Egenandelen er ... Ved tyveri")], CHUNKS)
    assert ge.check_quote_real([cite(quote="Egenandelen er … Ved tyveri")], CHUNKS)
    assert not ge.check_quote_real([cite(quote="Ved tyveri ... Egenandelen er")], CHUNKS)
    assert not ge.check_quote_real([cite(quote=" ... ")], CHUNKS)


def test_answer_policies_include_merged_sources():
    chunks = [{"doc_name": "a.pdf", "page_number": 1, "content": "Svaret står her.", "sources": [{"doc_name": "b.pdf", "page_number": 2}]},
              {"doc_name": "c.pdf", "page_number": 1, "content": "Noe annet.", "sources": []}]
    assert ge.answer_policies("Svaret står her.", chunks) == ["a.pdf", "b.pdf"]


# --- language (step 11) ---

def test_looks_english():
    assert ge.looks_english("If you want an increased insurance sum, the policy says this can be agreed by stating the total value.")
    assert not ge.looks_english("Nei. Psykisk skade regnes ikke som ulykkesskade med mindre det er en skade på kroppen.")
    assert not ge.looks_english("Maksimalt 10 millioner kroner per skadetilfelle.")


def test_language_check_in_run_checks():
    nq = q(question="Gjelder forsikringen for hytta?")
    assert ge.run_checks(nq, True, [cite()], CHUNKS, answer="Ja, det gjelder for hytta og er dekket.")["language"] is True
    assert ge.run_checks(nq, True, [cite()], CHUNKS, answer="Yes, the cabin is covered and you are insured for this.")["language"] is False
    assert ge.run_checks(nq, True, [cite()], CHUNKS)["language"] is None


def test_prompt_asks_for_the_question_language():
    assert "same language as the question" in rag.PROMPT
